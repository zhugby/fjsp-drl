"""按设备与兼容组构造有限批次，重量分配始终使用整数刻度。"""
from itertools import combinations

from .actions import BatchAction, BatchMember
from .candidates import action_identity


def round_robin(groups):
    """轮转各组的同一层元素，避免首个工单或兼容组耗尽全部预算。"""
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
    """按确定顺序填充容量，最后一个成员可只分配尾量。"""
    members = []
    for op in order:
        units = min(remaining[op], capacity)
        if units:
            members.append(BatchMember(op, units))
            capacity -= units
        if not capacity:
            break
    # 成员顺序无业务含义，归一化后便于直接比较与稳定去重。
    return BatchAction(machine_id, tuple(sorted(members, key=lambda m: m.operation_id)))


def group_batches(instance, data, machine_id, pool, ready_times, config, counters):
    """同一兼容组中保留单成员、不同种子填充及小规模子集候选。"""
    remaining = data["remaining"]
    capacity = instance.machines_by_id[machine_id].batch_capacity_units
    pool = sorted(pool)
    # 三种顺序同时影响种子挑选，减少仅按 ID 选种子导致的单一偏好。
    orders = [
        sorted(pool, key=lambda op: (ready_times[op], op)),
        sorted(pool, key=lambda op: (-remaining[op], op)),
        sorted(pool, key=lambda op: (remaining[op], op)),
    ]
    seeds = list(dict.fromkeys(round_robin(orders)))[:config.batch_seed_limit]
    counters["seed_operations_omitted"] += len(pool) - len(seeds)
    # 先轮转单成员和多成员方案，使较小设备预算也有机会包含合批。
    singles = [fill_batch(machine_id, [op], remaining, capacity) for op in seeds]
    filled = [fill_batch(machine_id, [seed] + [op for op in order if op != seed],
                         remaining, capacity) for seed in seeds for order in orders]
    subsets = []
    if len(pool) <= config.subset_threshold:
        for size in range(2, len(pool) + 1):
            for subset in combinations(pool, size):
                subsets.append(fill_batch(machine_id, subset, remaining, capacity))
    else:
        counters["subset_groups_skipped"] += 1
    seen, actions = set(), []
    for action in round_robin([singles, filled, subsets]):
        counters["raw_batch_proposals"] += 1
        _, key = action_identity(action)
        if key in seen:
            counters["batch_duplicates_removed"] += 1
            continue
        seen.add(key)
        actions.append(action)
    return actions


def build_batch_groups(instance, data, eligible, ready_times, config):
    """按设备、工序和前置规则分组；返回受每设备预算约束的候选序列。"""
    counters = dict(raw_batch_proposals=0, batch_duplicates_removed=0,
                    seed_operations_omitted=0, subset_groups_skipped=0,
                    per_machine_candidates_omitted=0)
    pools = {}
    for opid in eligible:
        op = instance.operations_by_id[opid]
        if op.operation_code not in ("Z0706", "Z0557"):
            continue
        product = instance.jobs_by_id[op.job_id].product_name if op.operation_code == "Z0706" else ""
        for option in instance.options_by_operation[opid]:
            key = (option.machine_id, op.operation_code, product, option.intrinsic_setup_min)
            pools.setdefault(key, []).append(opid)
    by_machine = {}
    for key, pool in sorted(pools.items()):
        mid = key[0]
        actions = group_batches(instance, data, mid, pool, ready_times, config, counters)
        by_machine.setdefault(mid, []).append(actions)
    groups = []
    for mid, compatible_groups in sorted(by_machine.items()):
        actions = list(round_robin(compatible_groups))
        counters["per_machine_candidates_omitted"] += max(0, len(actions) - config.per_machine_batch_budget)
        groups.append(actions[:config.per_machine_batch_budget])
    return groups, counters
