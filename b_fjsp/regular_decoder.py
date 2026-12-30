"""共同时间计算与常规工序解码。"""
from decimal import Decimal, ROUND_CEILING

from .calendar import WorkCalendar
from .schedule import DecodeFailure, ScheduledTask, TaskMember, TaskPhase

ZERO = Decimal(0)


def operation(instance, data, operation_id):
    """取得可继续安排的原工序，拒绝初始覆盖和已排完工序。"""
    if operation_id not in instance.operations_by_id:
        raise DecodeFailure("unknown_operation", "工序不存在", "INVALID_ACTION")
    initial = instance.operation_initial_states_by_id.get(operation_id)
    if initial:
        reason = "operation_in_progress" if initial.status == "in_progress" else "operation_inventory_covered"
        raise DecodeFailure(reason, "工序已由初始状态覆盖")
    if data["remaining"][operation_id] == 0:
        raise DecodeFailure("operation_fully_allocated", "工序已全部安排")
    return instance.operations_by_id[operation_id]


def option(instance, op, machine):
    """取得工序与设备的产能选项，拒绝不存在或不匹配的设备。"""
    if machine not in instance.machines_by_id:
        raise DecodeFailure("unknown_machine", "设备不存在", "INVALID_ACTION")
    selected = instance.options_by_pair.get((op, machine))
    if selected is None:
        raise DecodeFailure("machine_not_eligible", "设备不是该工序的候选设备")
    return selected


def ready(instance, data, op):
    """取自身齐套与前序最晚流转的最大值，前序余量必须为零。"""
    row = instance.operations_by_id[op]
    predecessor = instance.predecessor_by_operation.get(op)
    # 部分拆批即使已有预计结束时刻，剩余需求未安排时仍不能放行后序。
    if predecessor:
        if data["remaining"][predecessor]:
            raise DecodeFailure("predecessor_not_fully_allocated", "前序尚有未排量",
                                predecessor_remaining_qty_kg=data["remaining"][predecessor] *
                                instance.config.weight_step_kg)
        return max(row.material_ready_min, data["flow"][predecessor])
    return row.material_ready_min


def duration(instance, op, machine, units):
    """根据本次分配重量计算基础生产时间，速率模式向上取整。"""
    selected = option(instance, op, machine)
    if selected.processing_mode == "fixed":
        return selected.fixed_processing_min
    qty = units * instance.config.weight_step_kg
    return (qty * 60 / selected.rate_kg_per_hour).to_integral_value(rounding=ROUND_CEILING)


def build_task(instance, data, machine, start, allocations, *, prep=ZERO, transport=None, offset=0):
    """按日历逐段生成任务，统一维护占机、生产、释放和成员流转时刻。"""
    cal = WorkCalendar(instance.calendars_by_machine[machine])
    if not cal.is_open(start):
        raise DecodeFailure("invalid_start", "占机开始必须位于工作窗口")
    setups = {option(instance, op, machine).intrinsic_setup_min for op, _ in allocations}
    code = instance.operations_by_id[allocations[0][0]].operation_code
    # 新版拌胶允许不同固有前置合批，统一执行最长前置；烧结仍沿用原工艺口径。
    if code != "Z0706" and len(setups) != 1:
        raise DecodeFailure("ambiguous_batch_setup", "批内固有前置不一致")
    # 各阶段顺次占用同一设备；自然时间跨度可以包含停班间隙。
    phases = []
    current = start

    def add(kind, work):
        """从当前阶段末端继续累计作业，并记录阶段起止和有效时长。"""
        nonlocal current
        end = cal.advance(current, work)
        phases.append(TaskPhase(kind, current, end, work))
        current = end

    add("pretreatment", prep)
    add("setup", max(setups))
    add("production", max(duration(instance, op, machine, units) for op, units in allocations))
    code = instance.operations_by_id[allocations[0][0]].operation_code
    if code == "Z0548":
        add("detection", instance.config.rules.ball_detection_min)
    # 球磨生产结束包含检测；拌胶转运位于生产结束之后，但继续占机。
    production_end = current
    if transport is not None:
        add("transport", transport)
    # 不占机后置可以因成员不同而不同，因此流转时刻保存在成员上。
    members = tuple(TaskMember(op, units, units * instance.config.weight_step_kg,
                               current + option(instance, op, machine).post_process_min)
                    for op, units in allocations)
    return ScheduledTask(f"T{len(data['tasks']) + offset + 1:05d}", machine, code, tuple(phases),
                         members, start, production_end, current)


def decode_regular(instance, data, action):
    """整单安排压制、干袋或挤压，生产结束释放设备。"""
    op = operation(instance, data, action.operation_id)
    if op.operation_code not in ("Z0551", "Z0588", "Z0553"):
        raise DecodeFailure("wrong_action_type", "该工序须使用联合或批处理动作", "INVALID_ACTION")
    option(instance, action.operation_id, action.machine_id)
    lower = max(ready(instance, data, action.operation_id), data["machines"][action.machine_id]["available_min"])
    cal = WorkCalendar(instance.calendars_by_machine[action.machine_id])
    task = build_task(instance, data, action.machine_id, cal.next_open(lower),
                      [(action.operation_id, data["remaining"][action.operation_id])])
    return (task,), {}
