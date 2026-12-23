"""喷雾历史规则及分段日历球磨喷雾联排。"""
from decimal import Decimal

from .calendar import WorkCalendar
from .regular_decoder import build_task, duration, operation, option, ready
from .schedule import DecodeFailure


def spray_setup(instance, data, op, machine):
    """按洗塔、换型、无切换优先级计算本单前处理及触发原因。"""
    job = instance.jobs_by_id[instance.operations_by_id[op].job_id]
    state, rules = data["machines"][machine], instance.config.rules
    causes = []
    if state["last_material_type"] is not None and state["last_material_type"] != job.material_type:
        causes.append("material_type_changed")
    if state["last_particle_grade"] == "coarse" and job.particle_grade == "fine":
        causes.append("coarse_to_fine")
    if state["qty_since_wash_kg"] + instance.operations_by_id[op].required_qty_kg >= rules.spray_wash_threshold_kg:
        causes.append("wash_threshold_reached")
    # 多个洗塔原因可同时记录，但只安排一次洗塔，且不再叠加换型。
    if causes:
        return "wash", rules.spray_wash_min, causes
    if state["last_material_code"] is not None and state["last_material_code"] != job.material_code:
        return "change", rules.spray_change_min, ["material_code_changed"]
    return "none", Decimal(0), []


def joint_times(ball_cal, spray_cal, ball_lower, spray_lower, ball_work, prep, spray_ready,
                latest_anchor=None):
    """双指针求可达锚点区间交集，复杂度随日历段数增长。"""
    # 双方的结束区间分别对应球磨完成和喷雾前处理完成。
    ball_intervals = iter(ball_cal.end_intervals(ball_lower, ball_work))
    spray_intervals = iter(spray_cal.end_intervals(spray_lower, prep))
    ball = next(ball_intervals, None)
    spray = next(spray_intervals, None)
    while ball is not None and spray is not None:
        lo = max(ball[0], spray[0], spray_ready)
        hi = min(ball[1], spray[1])
        if latest_anchor is not None:
            hi = min(hi, latest_anchor)
        lo_closed = (lo != ball[0] or ball[2]) and (lo != spray[0] or spray[2])
        hi_closed = (hi != ball[1] or ball[3]) and (hi != spray[1] or spray[3])
        # 固有前置必须从喷雾工作窗口内实际启动。
        hi_closed = hi_closed and spray_cal.is_open(hi)
        if lo < hi or (lo == hi and lo_closed and hi_closed):
            # 连续时间开区间可能只有下确界，没有最早元素。固定选择内部中点。
            anchor = lo if lo_closed and spray_cal.is_open(lo) else (lo + hi) / 2
            if spray_cal.is_open(anchor):
                bs = ball_cal.start_for_end(anchor, ball_work, ball_lower)
                ss = spray_cal.start_for_end(anchor, prep, spray_lower)
                if bs is not None and ss is not None:
                    return bs, ss, anchor
        # 较早结束的区间已穷尽交集，单调前移该侧，避免按分钟枚举。
        if ball[1] <= spray[1]:
            ball = next(ball_intervals, None)
        else:
            spray = next(spray_intervals, None)
    raise DecodeFailure("no_joint_anchor", "有限日历内不存在零等待衔接",
                        "NO_FEASIBLE_WINDOW")


def decode_joint(instance, data, action):
    """求两设备共同锚点，并生成同时提交的球磨、喷雾任务。"""
    route = instance.operations_by_job.get(action.job_id)
    if route is None:
        raise DecodeFailure("unknown_job", "工单不存在", "INVALID_ACTION")
    ball, spray = route[:2]
    operation(instance, data, ball.operation_id)
    operation(instance, data, spray.operation_id)
    bo = option(instance, ball.operation_id, action.ball_machine_id)
    option(instance, spray.operation_id, action.spray_machine_id)
    if bo.post_process_min:
        raise DecodeFailure("zero_wait_post_conflict", "球磨非零后置与严格零等待锚点冲突")
    kind, prep, causes = spray_setup(instance, data, spray.operation_id, action.spray_machine_id)
    bc = WorkCalendar(instance.calendars_by_machine[action.ball_machine_id])
    sc = WorkCalendar(instance.calendars_by_machine[action.spray_machine_id])
    bl = max(ready(instance, data, ball.operation_id),
             data["machines"][action.ball_machine_id]["available_min"])
    sl = data["machines"][action.spray_machine_id]["available_min"]
    if instance.config.rules.spray_pretreatment_waits_for_material:
        sl = max(sl, spray.material_ready_min)
    bw = bo.intrinsic_setup_min + duration(instance, ball.operation_id, action.ball_machine_id,
                                         data["remaining"][ball.operation_id]) + instance.config.rules.ball_detection_min
    so = option(instance, spray.operation_id, action.spray_machine_id)
    # 锚点之后仍须容纳喷雾前置和生产，先反推最晚允许的锚点上界。
    suffix = so.intrinsic_setup_min + duration(instance, spray.operation_id, action.spray_machine_id,
                                               data["remaining"][spray.operation_id])
    latest = sc.start_for_end(sc.windows[-1][1], suffix, Decimal(0))
    if latest is None:
        raise DecodeFailure("calendar_exhausted", "喷雾日历无法容纳完整前置和生产", "NO_FEASIBLE_WINDOW")
    bs, ss, anchor = joint_times(bc, sc, bl, sl, bw, prep, spray.material_ready_min, latest)
    bt = build_task(instance, data, action.ball_machine_id, bs,
                    [(ball.operation_id, data["remaining"][ball.operation_id])])
    st = build_task(instance, data, action.spray_machine_id, ss,
                    [(spray.operation_id, data["remaining"][spray.operation_id])], prep=prep, offset=1)
    return (bt, st), dict(anchor_min=anchor, pretreatment=kind,
                          pretreatment_work_min=prep, pretreatment_causes=causes)


def decode_wip_spray(instance, data, action):
    """以在制球磨结束为固定锚点反推喷雾前处理开始。"""
    spray = operation(instance, data, action.operation_id)
    if spray.operation_code != "Z0549":
        raise DecodeFailure("wrong_action_type", "动作仅适用于在制球磨后的喷雾", "INVALID_ACTION")
    predecessor = instance.predecessor_by_operation.get(spray.operation_id)
    initial = instance.operation_initial_states_by_id.get(predecessor)
    if initial is None or initial.status != "in_progress":
        raise DecodeFailure("missing_in_progress_ball", "前序必须为在制球磨", "INVALID_ACTION")
    option(instance, spray.operation_id, action.machine_id)
    kind, prep, causes = spray_setup(instance, data, spray.operation_id, action.machine_id)
    cal = WorkCalendar(instance.calendars_by_machine[action.machine_id])
    # 在制球磨的锚点来自业务输入，后续喷雾无法通过推迟球磨来迁就设备。
    anchor = initial.production_end_min
    lower = data["machines"][action.machine_id]["available_min"]
    if instance.config.rules.spray_pretreatment_waits_for_material:
        lower = max(lower, spray.material_ready_min)
    earliest = cal.earliest_end(lower, prep)
    start = cal.start_for_end(anchor, prep, lower)
    if start is None or not cal.is_open(anchor) or ready(instance, data, spray.operation_id) > anchor:
        raise DecodeFailure("fixed_zero_wait_anchor_unreachable", "设备无法匹配固定零等待锚点",
                            fixed_anchor_min=anchor, earliest_intrinsic_setup_min=earliest)
    task = build_task(instance, data, action.machine_id, start,
                      [(spray.operation_id, data["remaining"][spray.operation_id])], prep=prep)
    return (task,), dict(anchor_min=anchor, pretreatment=kind, pretreatment_work_min=prep,
                         pretreatment_causes=causes)
