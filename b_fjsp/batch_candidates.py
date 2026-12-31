"""按设备和兼容组生成策略提案，轮转分配预算并合并重复动作的来源。"""
from itertools import combinations
from time import perf_counter

from .actions import BatchAction, BatchMember
from .batch_operators import BatchProposal, operator_orders
from .batch_strategies import BUILDERS, BatchContext, operator_batches
from .candidates import action_identity


def round_robin(groups):
    """轮转各组同层元素，避免首个工单或策略耗尽全部预算。"""
    iterators = [iter(group) for group in groups]
    while iterators:
        remaining = []
        for iterator in iterators:
            try:
                yield next(iterator)
                remaining.append(iterator)
            except StopIteration:
                pass
        iterators = remaining


def fill_batch(machine_id, order, remaining, capacity):
    """仅分配提案的局部数量，最后一个成员可取尾量，正式状态保持不变。"""
    members = []
    for op in order:
        units = min(remaining[op], capacity)
        if units:
            members.append(BatchMember(op, units))
            capacity -= units
        if not capacity:
            break
    return BatchAction(machine_id, tuple(sorted(members, key=lambda m: m.operation_id)))


def group_batches(instance, data, machine_id, pool, ready_times, config, counters, *, expanded=False):
    """普通搜索受种子与算子预算限制；保底恢复全部种子并追加单成员方案。"""
    remaining = data["remaining"]
    capacity = instance.machines_by_id[machine_id].batch_capacity_units
    pool = sorted(pool)
    orders = operator_orders(pool, remaining, ready_times)
    seeds = list(dict.fromkeys(round_robin(orders.values())))
    if not expanded:
        counters["seed_operations_omitted"] += max(0, len(seeds) - config.batch_seed_limit)
        seeds = seeds[:config.batch_seed_limit]
    strategies = {}
    context = BatchContext(instance, data, machine_id, tuple(pool), ready_times)
    for name in config.operators.enabled:
        started = perf_counter()
        if name == "single":
            actions = [fill_batch(machine_id, [op], remaining, capacity) for op in seeds]
        elif name == "subset":
            actions = []
            if len(pool) <= config.subset_threshold:
                for size in range(2, len(pool) + 1):
                    actions.extend(fill_batch(machine_id, subset, remaining, capacity)
                                   for subset in combinations(pool, size))
            else:
                counters["subset_groups_skipped"] += 1
        elif name in BUILDERS:
            actions = operator_batches(name, context, seeds, config.operators)
        else:
            order = orders[name]
            actions = [fill_batch(machine_id, [seed] + [op for op in order if op != seed],
                                  remaining, capacity) for seed in seeds]
        stat = counters["by_operator"].setdefault(name, dict(proposed=0, retained=0, budget_omitted=0))
        stat["proposed"] += len(actions)
        kept = actions if expanded else actions[:config.operators.per_operator_budget]
        stat["retained"] += len(kept)
        stat["budget_omitted"] += len(actions) - len(kept)
        strategies[name] = kept
        counters["_operator_construction_seconds"][name] = (
            counters["_operator_construction_seconds"].get(name, 0.0) + perf_counter() - started)
    if expanded:
        # 单成员保底不依赖普通算子开关，可恢复被种子、兼容组及策略配额遮蔽的工序。
        strategies["fallback_single"] = [fill_batch(machine_id, [op], remaining, capacity) for op in pool]
        stat = counters["by_operator"].setdefault("fallback_single", dict(proposed=0, retained=0, budget_omitted=0))
        stat["proposed"] += len(pool)
        stat["retained"] += len(pool)
    merged = {}
    for name, action in round_robin([[(name, a) for a in actions] for name, actions in strategies.items()]):
        counters["raw_batch_proposals"] += 1
        key = action_identity(action)[1]
        if key in merged:
            counters["batch_duplicates_removed"] += 1
            if name in counters["by_operator"]:
                stat = counters["by_operator"][name]
                stat["duplicates_removed"] = stat.get("duplicates_removed", 0) + 1
            previous = merged[key]
            merged[key] = BatchProposal(action, tuple(sorted(set(previous.sources) | {name})))
        else:
            merged[key] = BatchProposal(action, (name,))
    return list(merged.values())


def build_batch_groups(instance, data, eligible, ready_times, config, *, expanded=False):
    """拌胶按同品名分组且允许不同前置；烧结保留原来的前置一致规则。"""
    counters = dict(raw_batch_proposals=0, batch_duplicates_removed=0, seed_operations_omitted=0,
                    subset_groups_skipped=0, per_machine_candidates_omitted=0, by_operator={},
                    _operator_construction_seconds={})
    pools = {}
    for opid in eligible:
        op = instance.operations_by_id[opid]
        if op.operation_code not in ("Z0706", "Z0557"):
            continue
        mixing = op.operation_code == "Z0706"
        product = instance.jobs_by_id[op.job_id].product_name if mixing else ""
        for option in instance.options_by_operation[opid]:
            key = (option.machine_id, op.operation_code, product, 0 if mixing else option.intrinsic_setup_min)
            pools.setdefault(key, []).append(opid)
    by_machine = {}
    for key, pool in sorted(pools.items()):
        mid = key[0]
        actions = group_batches(instance, data, mid, pool, ready_times, config, counters, expanded=expanded)
        by_machine.setdefault(mid, []).append(actions)
    groups = []
    for mid, compatible_groups in sorted(by_machine.items()):
        actions = list(round_robin(compatible_groups))
        kept = actions if expanded else actions[:config.per_machine_batch_budget]
        counters["per_machine_candidates_omitted"] += len(actions) - len(kept)
        groups.append(kept)
    return groups, counters
