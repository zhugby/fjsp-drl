"""拌胶和烧结批处理。"""
from decimal import ROUND_CEILING

from .actions import BatchMember
from .calendar import WorkCalendar
from .regular_decoder import build_task, operation, option, ready
from .schedule import DecodeFailure


def decode_batch(instance, data, action):
    """检查批次兼容性、剩余量和容量，再计算批内同步及拌胶转运。"""
    if not isinstance(action.members, tuple) or not action.members:
        raise DecodeFailure("invalid_members", "批次须包含非空成员元组", "INVALID_ACTION")
    # 同一工序在批内只能出现一次，避免隐式合并掩盖超量分配。
    seen = set()
    codes, products, allocations = set(), set(), []
    for member in action.members:
        if not isinstance(member, BatchMember):
            raise DecodeFailure("invalid_members", "批次成员类型无效", "INVALID_ACTION")
        if not isinstance(member.operation_id, str):
            raise DecodeFailure("invalid_id", "成员工序 ID 必须为字符串", "INVALID_ACTION")
        op = operation(instance, data, member.operation_id)
        if member.operation_id in seen:
            raise DecodeFailure("duplicate_member", "同一工序在批次内重复", "INVALID_ACTION")
        seen.add(member.operation_id)
        if type(member.qty_units) is not int or member.qty_units <= 0:
            raise DecodeFailure("invalid_quantity", "分配量须为正整数重量刻度", "INVALID_ACTION")
        if member.qty_units > data["remaining"][member.operation_id]:
            raise DecodeFailure("quantity_exceeds_remaining", "分配量超过剩余量")
        option(instance, member.operation_id, action.machine_id)
        codes.add(op.operation_code)
        products.add(instance.jobs_by_id[op.job_id].product_name)
        allocations.append((member.operation_id, member.qty_units))
    if len(codes) != 1 or not codes <= {"Z0706", "Z0557"}:
        raise DecodeFailure("wrong_action_type", "批次须全部为同种拌胶或烧结工序", "INVALID_ACTION")
    code = next(iter(codes))
    if code == "Z0706" and len(products) != 1:
        raise DecodeFailure("different_product_names", "拌胶成员品名须一致")
    total = sum(units for _, units in allocations)
    capacity = instance.machines_by_id[action.machine_id].batch_capacity_units
    if capacity is None or total > capacity:
        raise DecodeFailure("batch_capacity_exceeded", "批次超过设备容量",
                            batch_qty_kg=total * instance.config.weight_step_kg,
                            capacity_kg=instance.machines_by_id[action.machine_id].batch_capacity_kg)
    # 全批等待最晚就绪成员，确保批内同步开始。
    lower = max(data["machines"][action.machine_id]["available_min"],
                *(ready(instance, data, op) for op, _ in allocations))
    transport = None
    qty = total * instance.config.weight_step_kg
    if code == "Z0706":
        rules = instance.config.rules
        # 阶梯重量向上取整，120 kg 和 121 kg 会产生不同转运时长。
        steps = (qty / rules.mixing_transport_step_kg).to_integral_value(rounding=ROUND_CEILING)
        transport = rules.mixing_transport_base_min + steps * rules.mixing_transport_step_min
    start = WorkCalendar(instance.calendars_by_machine[action.machine_id]).next_open(lower)
    task = build_task(instance, data, action.machine_id, start, allocations, transport=transport)
    return (task,), dict(batch_qty_kg=qty,
                         remaining_qty_kg={op: (data["remaining"][op] - units) * instance.config.weight_step_kg
                                           for op, units in allocations})
