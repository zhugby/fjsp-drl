"""独立核验最终任务，通过日历区间求交重算阶段，避免依赖解码过程。"""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING
from typing import Optional

from .models import BusinessInstance
from .schedule import ScheduledTask, TaskMember, TaskPhase
from .schedule_metrics import derive_spray_events, recompute_metrics

ZERO = Decimal(0)
TOLERANCE = Decimal("0.00000001")
MACHINE_TYPES = {
    "Z0548": "ball_mill", "Z0549": "spray_dryer", "Z0551": "press",
    "Z0588": "dry_bag", "Z0706": "rubber_mixer", "Z0553": "extruder",
    "Z0557": "sintering_furnace",
}


@dataclass(frozen=True)
class ScheduleIssue:
    """一项排程问题，同时定位相关任务、原工序和设备。"""
    code: str
    message: str
    task_ids: tuple = ()
    operation_ids: tuple = ()
    machine_ids: tuple = ()
    field: Optional[str] = None
    actual: object = None
    expected: object = None
    severity: str = "error"


@dataclass
class ScheduleValidationReport:
    """完整性与本次校验有效性分别报告；无法可靠解释的指标保持为空。"""
    valid: bool = False
    complete: bool = False
    issues: list = field(default_factory=list)
    remaining_qty_kg: dict = field(default_factory=dict)
    recomputed_metrics: Optional[dict] = None


def finite_number(value):
    """只接受精确有限数值，布尔值和浮点特殊值均不能进入时间计算。"""
    return type(value) is int or isinstance(value, Decimal) and value.is_finite()


class ScheduleValidator:
    """先核对结构，再按任务、设备和路线独立验证业务约束。"""
    def __init__(self, instance, require_complete):
        """保存只读实例与本次验收要求，内部索引均从任务重新建立。"""
        self.instance = instance
        self.require_complete = require_complete
        self.report = ScheduleValidationReport()
        self.by_operation = defaultdict(list)

    def issue(self, code, message, task=None, *, tasks=(), operations=(), field=None,
              actual=None, expected=None, severity="error"):
        """为规则失败记录实际值和预期值，便于控制台定位与测试断言。"""
        related = (task,) if task else tuple(tasks)
        self.report.issues.append(ScheduleIssue(
            code, message, tuple(t.task_id for t in related),
            tuple(operations) or tuple(m.operation_id for t in related for m in t.members),
            tuple(dict.fromkeys(t.machine_id for t in related)), field, actual, expected, severity))

    def structure(self, tasks):
        """只把可安全进行算术和外键查询的任务传入业务检查。"""
        valid, ids = [], set()
        for task in tasks:
            if not isinstance(task, ScheduledTask):
                self.issue("INVALID_TASK", "任务必须为 ScheduledTask 对象")
                continue
            start_count = len(self.report.issues)
            if not all(isinstance(v, str) and v.strip() for v in
                       (task.task_id, task.machine_id, task.operation_code)):
                self.issue("INVALID_TASK_ID", "任务、设备、工序类型 ID 必须为非空字符串")
                continue
            if not isinstance(task.members, (tuple, list)) or not task.members:
                self.issue("INVALID_MEMBERS", "任务须有非空成员序列")
                continue
            if not all(isinstance(m, TaskMember) and isinstance(m.operation_id, str)
                       for m in task.members):
                self.issue("INVALID_MEMBERS", "任务成员类型或工序 ID 无效")
                continue
            if task.task_id in ids:
                self.issue("DUPLICATE_TASK_ID", "任务 ID 重复", task)
            ids.add(task.task_id)
            if task.machine_id not in self.instance.machines_by_id:
                self.issue("UNKNOWN_MACHINE", "任务设备不存在", task)
            if task.operation_code not in MACHINE_TYPES:
                self.issue("UNKNOWN_OPERATION_TYPE", "任务工序类型不存在", task)
            if not all(finite_number(v) for v in
                       (task.occupation_start_min, task.production_end_min, task.release_min)):
                self.issue("INVALID_TIME", "任务时间须为有限精确数值", task)
            seen = set()
            for member in task.members:
                if member.operation_id not in self.instance.operations_by_id:
                    self.issue("UNKNOWN_OPERATION", "任务成员工序不存在", task)
                if member.operation_id in seen:
                    self.issue("DUPLICATE_MEMBER", "同一任务中工序成员重复", task)
                seen.add(member.operation_id)
                if (type(member.qty_units) is not int or member.qty_units <= 0 or
                        not finite_number(member.qty_kg) or member.qty_kg <= 0):
                    self.issue("INVALID_QUANTITY", "成员数量须为正整数刻度及正 kg 数量", task)
                elif member.qty_kg != member.qty_units * self.instance.config.weight_step_kg:
                    self.issue("QUANTITY_UNIT_MISMATCH", "成员 kg 与整数刻度不一致", task)
                if not finite_number(member.flow_ready_min):
                    self.issue("INVALID_TIME", "成员流转时刻无效", task)
            kinds = ["pretreatment", "setup", "production"]
            if task.operation_code == "Z0548":
                kinds.append("detection")
            if task.operation_code == "Z0706":
                kinds.append("transport")
            if (not isinstance(task.phases, (tuple, list)) or
                    not all(isinstance(p, TaskPhase) for p in task.phases)):
                self.issue("INVALID_PHASES", "阶段须为 TaskPhase 序列", task)
            elif [p.kind for p in task.phases] != kinds:
                self.issue("INVALID_PHASE_SEQUENCE", "阶段缺失、重复或顺序不正确", task)
            elif not all(finite_number(v) for p in task.phases
                         for v in (p.start_min, p.end_min, p.work_min)):
                self.issue("INVALID_TIME", "阶段时间须为有限精确数值", task)
            if len(self.report.issues) == start_count:
                valid.append(task)
        return valid

    def task_rules(self, task, pretreatment):
        """从候选产能与成员数量重新计算各阶段要求，并核对日历边界。"""
        instance = self.instance
        machine = instance.machines_by_id[task.machine_id]
        code = task.operation_code
        if machine.machine_type != MACHINE_TYPES[code]:
            self.issue("MACHINE_TYPE_MISMATCH", "设备类型与任务工序不匹配", task)
        options = []
        for member in task.members:
            op = instance.operations_by_id[member.operation_id]
            if op.operation_code != code:
                self.issue("OPERATION_TYPE_MISMATCH", "成员与任务工序类型不同", task)
            option = instance.options_by_pair.get((member.operation_id, task.machine_id))
            if option is None:
                self.issue("MACHINE_NOT_ELIGIBLE", "成员在此设备上无候选产能", task)
            else:
                options.append((member, option))
        batch = code in ("Z0706", "Z0557")
        if not batch and len(task.members) != 1:
            self.issue("SINGLE_OPERATION_REQUIRED", "该工序每任务只允许一个原工序成员", task)
        if batch:
            total = sum(m.qty_units for m in task.members)
            if machine.batch_capacity_units is None or total > machine.batch_capacity_units:
                self.issue("BATCH_CAPACITY_EXCEEDED", "批次重量超过有效容量", task,
                           actual=total, expected=machine.batch_capacity_units)
        if code == "Z0706":
            products = {instance.jobs_by_id[instance.operations_by_id[m.operation_id].job_id].product_name
                        for m in task.members}
            if len(products) != 1:
                self.issue("DIFFERENT_PRODUCT_NAMES", "拌胶批次品名不同", task)
        if len(options) != len(task.members):
            return
        setups = {o.intrinsic_setup_min for _, o in options}
        # 独立从输入重新计算拌胶最长前置，不依赖解码器的聚合结果。
        if code != "Z0706" and len(setups) != 1:
            self.issue("AMBIGUOUS_BATCH_SETUP", "批内固有前置无法唯一确定", task)
            return
        production = max(o.fixed_processing_min if o.processing_mode == "fixed" else
                         (m.qty_kg * 60 / o.rate_kg_per_hour).to_integral_value(rounding=ROUND_CEILING)
                         for m, o in options)
        work = dict(pretreatment=pretreatment, setup=max(setups), production=production,
                    detection=instance.config.rules.ball_detection_min)
        if code == "Z0706":
            rules = instance.config.rules
            qty = sum(m.qty_kg for m in task.members)
            steps = (qty / rules.mixing_transport_step_kg).to_integral_value(rounding=ROUND_CEILING)
            work["transport"] = rules.mixing_transport_base_min + steps * rules.mixing_transport_step_min
        windows = instance.calendars_by_machine[task.machine_id]
        if not any(w.start_min <= task.occupation_start_min < w.end_min for w in windows):
            self.issue("START_OUTSIDE_CALENDAR", "占机开始不在工作窗口内", task)
        if task.occupation_start_min < instance.machine_initial_states_by_id[task.machine_id].available_min:
            self.issue("INITIAL_OCCUPATION_CONFLICT", "占机开始早于初始设备释放", task)
        cursor = task.occupation_start_min
        for phase in task.phases:
            required = work[phase.kind]
            if phase.start_min != cursor:
                self.issue("PHASE_GAP", "阶段之间出现空等或重叠", task, field=phase.kind)
            if phase.end_min < phase.start_min or phase.work_min != required:
                self.issue("PHASE_WORK_MISMATCH", "阶段声明作业量与原始输入不符", task, field=phase.kind,
                           actual=phase.work_min, expected=required)
            # 独立用区间交集核对工作量，并验证首次达到所需工作量的结束位置。
            pieces = [(max(phase.start_min, w.start_min), min(phase.end_min, w.end_min))
                      for w in windows if max(phase.start_min, w.start_min) < min(phase.end_min, w.end_min)]
            effective = sum((end - start for start, end in pieces), ZERO)
            endpoint = phase.end_min == phase.start_min if required == 0 else bool(pieces) and pieces[-1][1] == phase.end_min
            if effective != required or not endpoint:
                self.issue("PHASE_CALENDAR_MISMATCH", "阶段有效工作量或结束边界不正确", task,
                           field=phase.kind, actual=effective, expected=required)
            cursor = phase.end_min
        phases = {p.kind: p for p in task.phases}
        end_phase = phases["detection"] if code == "Z0548" else phases["production"]
        if task.production_end_min != end_phase.end_min or task.release_min != cursor:
            self.issue("TASK_BOUNDARY_MISMATCH", "任务生产结束或释放与阶段边界不一致", task)
        for member, option in options:
            expected = task.release_min + option.post_process_min
            if member.flow_ready_min != expected:
                self.issue("FLOW_TIME_MISMATCH", "成员流转时刻与释放加后置不符", task,
                           field="flow_ready_min", actual=member.flow_ready_min, expected=expected)

    def quantities(self, tasks):
        """按原工序重建数量分配；初始覆盖需求不能在本轮重复加工。"""
        instance = self.instance
        for task in tasks:
            for member in task.members:
                self.by_operation[member.operation_id].append((task, member))
        for opid, op in instance.operations_by_id.items():
            allocations = self.by_operation[opid]
            total = sum(member.qty_units for _, member in allocations)
            initial = opid in instance.operation_initial_states_by_id
            if initial and total:
                self.issue("INITIAL_OPERATION_RESCHEDULED", "库存或在制工序被重新安排",
                           tasks=[t for t, _ in allocations], operations=(opid,))
            if not initial and total > op.required_qty_units:
                self.issue("QUANTITY_EXCEEDED", "工序分配总量超过需求", tasks=[t for t, _ in allocations],
                           operations=(opid,), actual=total, expected=op.required_qty_units)
            if not initial and total < op.required_qty_units:
                self.report.remaining_qty_kg[opid] = (op.required_qty_units - total) * instance.config.weight_step_kg
            if op.operation_code not in ("Z0706", "Z0557") and allocations:
                if len(allocations) != 1 or total != op.required_qty_units:
                    self.issue("NON_BATCH_SPLIT", "常规及联排工序须整道加工一次", operations=(opid,))
        self.report.complete = not self.report.remaining_qty_kg and not any(
            i.code in ("QUANTITY_EXCEEDED", "INITIAL_OPERATION_RESCHEDULED") for i in self.report.issues)
        if self.require_complete and not self.report.complete:
            self.issue("INCOMPLETE_SCHEDULE", "仍有未排量或数量范围错误")

    def sequences(self, tasks):
        """核对设备完整占用、前序全部流转和球磨喷雾零等待。"""
        instance = self.instance
        for mid in instance.machines_by_id:
            sequence = sorted((t for t in tasks if t.machine_id == mid),
                              key=lambda t: (t.occupation_start_min, t.task_id))
            # 跟踪最大释放时刻，嵌套重叠也不会被相邻扫描漏过。
            previous = None
            for task in sequence:
                if previous is not None and task.occupation_start_min < previous.release_min:
                    self.issue("DEVICE_OVERLAP", "设备完整占机区间冲突", tasks=(previous, task))
                if previous is None or task.release_min > previous.release_min:
                    previous = task
        for task in tasks:
            phases = {p.kind: p for p in task.phases}
            gate = phases["setup"].start_min if task.operation_code == "Z0549" else task.occupation_start_min
            for member in task.members:
                op = instance.operations_by_id[member.operation_id]
                if gate < op.material_ready_min:
                    self.issue("MATERIAL_NOT_READY", "开工早于自身物料齐套", task)
                if (task.operation_code == "Z0549" and
                        instance.config.rules.spray_pretreatment_waits_for_material and
                        task.occupation_start_min < op.material_ready_min):
                    self.issue("MATERIAL_NOT_READY", "喷雾前处理早于规则要求的物料齐套", task)
                pred = instance.predecessor_by_operation.get(op.operation_id)
                if pred is None:
                    continue
                initial = instance.operation_initial_states_by_id.get(pred)
                allocations = self.by_operation[pred]
                if initial:
                    flow = initial.flow_ready_min
                elif sum(m.qty_units for _, m in allocations) == instance.operations_by_id[pred].required_qty_units:
                    flow = max(m.flow_ready_min for _, m in allocations)
                else:
                    self.issue("PREDECESSOR_INCOMPLETE", "后序存在但前序尚未全部安排", task, operations=(pred, op.operation_id))
                    continue
                if gate < flow:
                    self.issue("PRECEDENCE_VIOLATION", "后序早于全部前序流转完成", task,
                               actual=gate, expected=flow)
                if op.operation_code == "Z0549":
                    if initial and initial.status == "in_progress":
                        anchor = initial.production_end_min
                    elif len(allocations) == 1:
                        anchor = allocations[0][0].production_end_min
                    else:
                        self.issue("MISSING_ZERO_WAIT_HISTORY", "无法取得球磨生产结束锚点", task)
                        continue
                    if gate != anchor:
                        self.issue("ZERO_WAIT_VIOLATION", "球磨结束与喷雾固有前置开始不相等", task,
                                   actual=gate, expected=anchor)
                    windows = instance.calendars_by_machine[task.machine_id]
                    if not any(w.start_min <= gate < w.end_min for w in windows):
                        self.issue("ZERO_WAIT_OUTSIDE_CALENDAR", "零等待锚点处喷雾无法实际开工", task)

    def run(self, tasks, claimed_metrics):
        """聚合独立检查，只有可解释的排程才计算和比较指标。"""
        if not isinstance(tasks, Sequence) or isinstance(tasks, (str, bytes)):
            self.issue("INVALID_TASKS", "任务须为序列")
            return self.report
        safe = self.structure(tasks)
        self.quantities(safe)
        # 结构错误使任务语义不完整，保留数量诊断并跳过依赖阶段的检查。
        if len(safe) != len(tasks):
            self.report.complete = False
            return self.report
        spray_safe = [t for t in safe if t.operation_code == "Z0549" and len(t.members) == 1
                      and self.instance.machines_by_id[t.machine_id].machine_type == "spray_dryer"]
        _, pretreatments = derive_spray_events(self.instance, spray_safe)
        for task in safe:
            self.task_rules(task, pretreatments.get(task.task_id, ZERO))
        self.sequences(safe)
        blocking = [i for i in self.report.issues if i.code != "INCOMPLETE_SCHEDULE"]
        if not blocking:
            values, unavailable = recompute_metrics(self.instance, safe, complete=self.report.complete)
            self.report.recomputed_metrics = values
            for jid in unavailable:
                self.issue("MISSING_COMPLETION_HISTORY", "末道初始覆盖工单缺少生产完工历史",
                           operations=(self.instance.operations_by_job[jid][-1].operation_id,))
            if claimed_metrics is not None:
                self.compare_metrics(values, claimed_metrics)
        self.report.valid = not any(i.severity == "error" for i in self.report.issues)
        return self.report

    def compare_metrics(self, actual, claimed, path="metrics"):
        """核对调用方声称的指标；外部数值允许小量舍入差，缺项会报错。"""
        if isinstance(actual, dict):
            if not isinstance(claimed, Mapping):
                self.issue("METRIC_MISMATCH", "指标对象缺失或类型不符", field=path)
                return
            for key, value in actual.items():
                if key not in claimed:
                    self.issue("METRIC_MISMATCH", "缺少指标字段", field=f"{path}.{key}")
                else:
                    self.compare_metrics(value, claimed[key], f"{path}.{key}")
        elif isinstance(actual, list):
            if not isinstance(claimed, (list, tuple)) or len(actual) != len(claimed):
                self.issue("METRIC_MISMATCH", "指标列表长度或类型不符", field=path)
                return
            # 换洗事件按时间规范排序，与提交顺序无关。
            if actual and not all(isinstance(e, Mapping) and
                                  all(k in e for k in ("start_min", "machine_id", "operation_id"))
                                  and finite_number(e["start_min"])
                                  and isinstance(e["machine_id"], str)
                                  and isinstance(e["operation_id"], str) for e in claimed):
                self.issue("METRIC_MISMATCH", "换洗事件字段不完整或类型不符", field=path)
                return
            ordered = sorted(claimed, key=lambda e: (e["start_min"], e["machine_id"], e["operation_id"])) if actual else claimed
            for index, (a, c) in enumerate(zip(actual, ordered)):
                self.compare_metrics(a, c, f"{path}[{index}]")
        elif finite_number(actual):
            try:
                number = Decimal(str(claimed))
                # 只有加权目标允许序列化舍入，计数、阶段时刻与重量使用精确比较。
                rounded = path.endswith((".f1", ".f2", ".weighted_production_end_min"))
                tolerance = TOLERANCE if rounded else ZERO
                same = number.is_finite() and abs(Decimal(actual) - number) <= tolerance
            except (ValueError, ArithmeticError):
                same = False
            if not same:
                self.issue("METRIC_MISMATCH", "指标数值不一致", field=path, actual=claimed, expected=actual)
        elif actual != claimed:
            self.issue("METRIC_MISMATCH", "指标内容不一致", field=path, actual=claimed, expected=actual)


def validate_schedule(instance: BusinessInstance, tasks, *, require_complete=True, claimed_metrics=None):
    """验证任务序列，不修改原实例、任务或解码器状态。"""
    return ScheduleValidator(instance, require_complete).run(tasks, claimed_metrics)
