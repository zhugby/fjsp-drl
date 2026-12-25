"""从部分排程构造候选，并在同一状态版本调用解码器形成动作掩码。"""
from collections import Counter

from .actions import JointAction, RegularAction, SprayAfterWipAction
from .batch_candidates import build_batch_groups, round_robin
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


def build_action_groups(instance, data, config):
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
    batch, counters = build_batch_groups(instance, data, eligible, ready_times, config)
    return {"regular": list(round_robin(regular)), "joint": list(round_robin(joint)),
            "batch": list(round_robin(batch))}, counters


def generate_candidates(instance, state, config=None, *, reward_config=None, values=None):
    """返回有硬预算的确定性候选；全掩码为假时按配置扩大本轮试排范围。"""
    config = config or CandidateConfig()
    if not isinstance(config, CandidateConfig):
        raise TypeError("config 必须为 CandidateConfig")
    if state.instance is not instance:
        raise ValueError("状态与实例不匹配")
    # 必须在原状态试排，计划才能直接提交；克隆状态上的计划身份不同。
    with state.read_transaction() as (version, data):
        target_active = reward_config is not None and reward_config.stage == "stage2" and reward_config.f1_target_mask
        values = values if values is not None else objective_values(instance, data) if target_active else None
        groups, counters = build_action_groups(instance, data, config)
        limits = {"regular": config.regular_budget, "joint": config.joint_budget, "batch": config.batch_budget}
        selected = [groups[kind][:limits[kind]] for kind in ("regular", "joint", "batch")]
        pool = list(round_robin(selected))
        unique, seen = [], set()
        duplicate_count = 0
        for action in pool:
            kind, identity = action_identity(action)
            if identity in seen:
                duplicate_count += 1
                continue
            seen.add(identity)
            unique.append((kind, identity, action))
        cap = min(config.initial_candidates, config.max_candidates)
        candidates, attempts, target_expansions = [], 0, 0
        while True:
            for kind, identity, action in unique[len(candidates):cap]:
                result = preview(instance, state, action)
                candidates.append(Candidate(identity, kind, action, result.status, result.plan, result.issue))
            physical = any(c.plan is not None for c in candidates)
            allowed = physical
            if target_active:
                limit = reward_config.baseline.f1_limit + reward_config.f1_tolerance
                allowed = any(c.plan is not None and
                              projected_objectives(instance, data, values, c.plan).f1 <= limit
                              for c in candidates)
            if (allowed or len(candidates) == len(unique)
                    or cap >= config.max_candidates or attempts >= config.max_expansions):
                break
            # 只试排新增候选，不重复计算前缀，物理与目标扩展共享同一硬预算。
            target_expansions += int(physical and target_active)
            cap = min(config.max_candidates, cap * 2)
            attempts += 1
        mask = tuple(c.status == "FEASIBLE" and c.plan is not None for c in candidates)
        complete = not any(data["remaining"].values())
        status = "COMPLETE" if complete else "AVAILABLE" if any(mask) else "NO_CANDIDATE_FOUND"
        type_stats = {}
        for kind in groups:
            actual = [c for c in candidates if c.action_type == kind]
            type_stats[kind] = dict(proposed=len(groups[kind]), previewed=len(actual),
                                    feasible=sum(c.plan is not None for c in actual),
                                    budget_omitted=max(0, len(groups[kind]) - limits[kind]))
        failure_counts = Counter(c.issue.code for c in candidates if c.issue is not None)
        truncated = (len(candidates) < len(unique) or any(v["budget_omitted"] for v in type_stats.values())
                     or counters["per_machine_candidates_omitted"] > 0 or counters["seed_operations_omitted"] > 0)
        stats = dict(by_type=type_stats, candidates=len(candidates), feasible=sum(mask),
                     target_expansions=target_expansions,
                     previews=len(candidates), expansions=attempts, failure_reasons=dict(failure_counts),
                     duplicates_removed=duplicate_count + counters["batch_duplicates_removed"],
                     unpreviewed_pool_candidates=len(unique) - len(candidates), **counters)
        # 批次仅覆盖预定启发式方案，即使预算未截断也不能声称穷尽所有数量分配。
        coverage = dict(budget_truncated=bool(truncated), configured_pool_exhausted=len(candidates) == len(unique),
                        batch_search="heuristic", globally_exhaustive=False,
                        hard_limit_reached=len(candidates) >= config.max_candidates and len(candidates) < len(unique),
                        expansion_budget_exhausted=attempts == config.max_expansions and not any(mask) and len(candidates) < len(unique),
                        diagnostic="全部需求已安排" if complete else
                        "已找到可提交候选" if any(mask) else "当前受限搜索未找到可行动作，不代表实例全局不可行")
        batch = CandidateBatch(version, tuple(candidates), mask, status, freeze(stats), freeze(coverage))
        return apply_f1_target_mask(instance, data, batch, values, reward_config) if target_active else batch
