"""从部分排程构造候选，并在同一状态版本调用解码器形成动作掩码。"""
from collections import Counter
from dataclasses import replace
from time import perf_counter

from .actions import JointAction, RegularAction, SprayAfterWipAction
from .batch_candidates import build_batch_groups, round_robin
from .batch_operators import BatchProposal
from .candidates import Candidate, CandidateBatch, CandidateConfig, action_identity
from .decoder import freeze, preview
from .rewards import objective_values, projected_objectives
from .target_mask import apply_f1_target_mask


def eligible_operations(instance, data):
    """只检查前序是否已全部安排，允许预订晚齐套和未来释放的设备。"""
    eligible, ready_times = [], {}
    for opid in sorted(instance.pending_operation_ids):
        if not data["remaining"][opid]:
            continue
        predecessor = instance.predecessor_by_operation.get(opid)
        if predecessor and data["remaining"][predecessor]:
            continue
        op = instance.operations_by_id[opid]
        eligible.append(opid)
        ready_times[opid] = max(op.material_ready_min, data["flow"][predecessor]) if predecessor else op.material_ready_min
    return eligible, ready_times


def build_action_groups(instance, data, config, *, expanded=False):
    """常规按工序轮转，联排按工单轮转，批次按设备轮转。"""
    eligible, ready_times = eligible_operations(instance, data)
    regular, joint = [], []
    for opid in eligible:
        op = instance.operations_by_id[opid]
        options = sorted(instance.options_by_operation[opid], key=lambda o: o.machine_id)
        if op.operation_code in ("Z0551", "Z0588", "Z0553"):
            regular.append([RegularAction(opid, o.machine_id) for o in options])
        elif op.operation_code == "Z0548":
            spray = instance.operations_by_job[op.job_id][1]
            if data["remaining"][spray.operation_id]:
                spray_options = sorted(instance.options_by_operation[spray.operation_id], key=lambda o: o.machine_id)
                joint.append([JointAction(op.job_id, b.machine_id, s.machine_id)
                              for b in options for s in spray_options])
        elif op.operation_code == "Z0549":
            pred = instance.predecessor_by_operation[opid]
            initial = instance.operation_initial_states_by_id.get(pred)
            if initial and initial.status == "in_progress":
                joint.append([SprayAfterWipAction(opid, o.machine_id) for o in options])
    batch, counters = build_batch_groups(instance, data, eligible, ready_times, config, expanded=expanded)
    return {"regular": list(round_robin(regular)), "joint": list(round_robin(joint)),
            "batch": list(round_robin(batch))}, counters


def generate_candidates(instance, state, config=None, *, reward_config=None, values=None,
                        f1_target_mask_override=None):
    """普通分层预算搜索；全空时恢复裁剪范围，以独立上限执行保底试排。"""
    config = config or CandidateConfig()
    if not isinstance(config, CandidateConfig):
        raise TypeError("config 必须为 CandidateConfig")
    if state.instance is not instance:
        raise ValueError("状态与实例不匹配")
    if f1_target_mask_override is not None and type(f1_target_mask_override) is not bool:
        raise ValueError("F1 掩码覆盖值必须为布尔值或 None")
    started = perf_counter()
    with state.read_transaction() as (version, data):
        target_active = (reward_config is not None and reward_config.stage == "stage2"
                         and (reward_config.f1_target_mask if f1_target_mask_override is None
                              else f1_target_mask_override))
        values = values if values is not None else objective_values(instance, data) if target_active else None
        groups, counters = build_action_groups(instance, data, config)
        # 不修改构造器返回的统计对象，便于同一候选池重复试排与回归注入。
        counters = dict(counters)
        operator_construction_seconds = Counter(counters.pop("_operator_construction_seconds", {}))
        construction_seconds = perf_counter() - started
        limits = dict(regular=config.regular_budget, joint=config.joint_budget, batch=config.batch_budget)

        def normalized(pool):
            """按动作内容去重，同时合并所有来源，来源不进入动作身份。"""
            unique, duplicates = {}, 0
            for proposal in pool:
                action = proposal.action if isinstance(proposal, BatchProposal) else proposal
                kind, identity = action_identity(action)
                sources = proposal.sources if isinstance(proposal, BatchProposal) else (kind,)
                if identity in unique:
                    duplicates += 1
                    previous = unique[identity]
                    sources = tuple(sorted(set(previous[3]) | set(sources)))
                unique[identity] = (kind, identity, action, sources)
            return list(unique.values()), duplicates

        unique, duplicate_count = normalized(round_robin([groups[k][:limits[k]] for k in limits]))
        candidates, seen = [], set()
        preview_seconds, operator_seconds = 0.0, Counter()

        def add(items):
            """每个动作仅试排一次，重复动作仍补齐来源；状态版本始终保持锁定。"""
            nonlocal preview_seconds
            for kind, identity, action, sources in items:
                if identity in seen:
                    for i, previous in enumerate(candidates):
                        if previous.candidate_id == identity:
                            candidates[i] = Candidate(previous.candidate_id, previous.action_type, previous.action,
                                previous.status, previous.plan, previous.issue,
                                tuple(sorted(set(previous.sources) | set(sources))))
                            break
                    continue
                tick = perf_counter()
                result = preview(instance, state, action)
                elapsed = perf_counter() - tick
                preview_seconds += elapsed
                # 共享来源平分耗时，仅用于归因，不重复累计全局试排时长。
                for source in sources:
                    operator_seconds[source] += elapsed / len(sources)
                candidates.append(Candidate(identity, kind, action, result.status, result.plan, result.issue, sources))
                seen.add(identity)

        def allowed(candidate):
            """软惩罚模式仅要求物理可行，硬模式额外检查 F1 投影。"""
            return candidate.plan is not None and (not target_active or
                projected_objectives(instance, data, values, candidate.plan).f1 <=
                reward_config.baseline.f1_limit + reward_config.f1_tolerance)

        cap = min(config.initial_candidates, config.max_candidates)
        attempts, target_expansions = 0, 0
        while True:
            add(unique[len(candidates):cap])
            if (any(allowed(c) for c in candidates) or len(candidates) == len(unique)
                    or cap >= config.max_candidates or attempts >= config.max_expansions):
                break
            target_expansions += int(target_active and any(c.plan is not None for c in candidates))
            cap = min(config.max_candidates, cap * 2)
            attempts += 1

        fallback_used, fallback_counters, fallback_omitted = False, {}, 0
        normal_count = len(candidates)
        if (not any(allowed(c) for c in candidates) and any(data["remaining"].values())
                and config.max_expansions > 0 and config.fallback_max_previews > 0):
            fallback_used = True
            tick = perf_counter()
            expanded, fallback_counters = build_action_groups(instance, data, config, expanded=True)
            fallback_counters = dict(fallback_counters)
            operator_construction_seconds.update(fallback_counters.pop("_operator_construction_seconds", {}))
            construction_seconds += perf_counter() - tick
            # 轮转类型/设备/策略后恢复所有设备组合与种子；单成员不受普通策略开关限制。
            fallback, _ = normalized(round_robin([expanded[k] for k in limits]))
            fresh = [item for item in fallback if item[1] not in seen]
            fallback_omitted = max(0, len(fresh) - config.fallback_max_previews)
            add([item for item in fallback if item[1] in seen])
            add(fresh[:config.fallback_max_previews])

        mask = tuple(c.status == "FEASIBLE" and c.plan is not None for c in candidates)
        complete = not any(data["remaining"].values())
        status = "COMPLETE" if complete else "AVAILABLE" if any(mask) else "NO_CANDIDATE_FOUND"
        type_stats = {}
        for kind in groups:
            actual = [c for c in candidates if c.action_type == kind]
            type_stats[kind] = dict(proposed=len(groups[kind]), previewed=len(actual),
                                    feasible=sum(c.plan is not None for c in actual),
                                    budget_omitted=max(0, len(groups[kind]) - limits[kind]))
        operator_stats = {name: dict(stat) for name, stat in counters["by_operator"].items()}
        for candidate in candidates:
            for source in candidate.sources:
                stat = operator_stats.setdefault(source, dict(proposed=0, retained=0, budget_omitted=0))
                stat["previewed"] = stat.get("previewed", 0) + 1
                stat["feasible"] = stat.get("feasible", 0) + int(candidate.plan is not None)
                stat["preview_failed"] = stat.get("preview_failed", 0) + int(candidate.plan is None)
        failure_counts = Counter(c.issue.code for c in candidates if c.issue is not None)
        unpreviewed = sum(item[1] not in seen for item in unique)
        truncated = (unpreviewed or any(v["budget_omitted"] for v in type_stats.values())
                     or counters["per_machine_candidates_omitted"] or counters["seed_operations_omitted"]
                     or any(v["budget_omitted"] for v in counters["by_operator"].values()) or fallback_omitted)
        stats = dict(by_type=type_stats, candidates=len(candidates), feasible=sum(mask),
                     target_expansions=target_expansions, previews=len(candidates), expansions=attempts,
                     failure_reasons=dict(failure_counts),
                     duplicates_removed=duplicate_count + counters["batch_duplicates_removed"],
                     unpreviewed_pool_candidates=unpreviewed, **counters)
        stats.update(by_operator=operator_stats, fallback_used=fallback_used,
                     fallback_previews=len(candidates)-normal_count, fallback_stats=fallback_counters,
                     fallback_candidates_omitted=fallback_omitted)
        coverage = dict(budget_truncated=bool(truncated), configured_pool_exhausted=not unpreviewed,
                        batch_search="heuristic", globally_exhaustive=False,
                        hard_limit_reached=normal_count >= config.max_candidates and bool(unpreviewed),
                        expansion_budget_exhausted=attempts == config.max_expansions and not any(mask) and bool(unpreviewed),
                        fallback_used=fallback_used, fallback_limit_reached=bool(fallback_omitted),
                        diagnostic="全部需求已安排" if complete else
                        "已找到可提交候选" if any(mask) else "当前受限搜索未找到可行动作，不代表实例全局不可行")
        batch = CandidateBatch(version, tuple(candidates), mask, status, freeze(stats), freeze(coverage))
        if target_active:
            batch = apply_f1_target_mask(instance, data, batch, values, reward_config, enabled=True)
        # 总计时包含硬模式的目标掩码和最终诊断，单项计时只记录对应计算阶段。
        timings = freeze(dict(construction_seconds=construction_seconds, preview_seconds=preview_seconds,
                              by_operator_construction_seconds=dict(operator_construction_seconds),
                              by_operator_preview_seconds=dict(operator_seconds),
                              total_seconds=perf_counter()-started))
        return replace(batch, timings=timings)
