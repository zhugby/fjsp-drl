"""不可变任务、试排结果和提交凭据。"""
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional, Tuple


class DecodeFailure(ValueError):
    """可预期的业务失败，规则码和详情用于试排诊断及回放核对。"""
    def __init__(self, code, message, status="CONSTRAINT_VIOLATION", **details):
        """保存稳定规则码、失败状态、中文说明和上下文数据。"""
        self.code = code
        self.message = message
        self.status = status
        self.details = details
        super().__init__(message)


@dataclass(frozen=True)
class TaskPhase:
    """一个连续占机阶段，有效作业时长可能小于跨班自然时间跨度。"""
    kind: str
    start_min: Decimal
    end_min: Decimal
    work_min: Decimal


@dataclass(frozen=True)
class TaskMember:
    """任务与原工序的数量归属，以及成员自己的流转完成时刻。"""
    operation_id: str
    qty_units: int
    qty_kg: Decimal
    flow_ready_min: Decimal


@dataclass(frozen=True)
class ScheduledTask:
    """一次设备加工活动，批成员共用阶段时间线和完整占机区间。"""
    task_id: str
    machine_id: str
    operation_code: str
    phases: Tuple[TaskPhase, ...]
    members: Tuple[TaskMember, ...]
    occupation_start_min: Decimal
    production_end_min: Decimal
    release_min: Decimal

    def to_reference(self):
        """导出与 expected.json 对齐的时间字段，便于逐项回放核对。"""
        phases = {p.kind: p for p in self.phases}
        result = dict(
            machine_id=self.machine_id, occupation_start_min=self.occupation_start_min,
            intrinsic_setup_start_min=phases["setup"].start_min,
            production_start_min=phases["production"].start_min,
            production_end_min=self.production_end_min, release_min=self.release_min,
            members=[dict(operation_id=m.operation_id, qty_kg=m.qty_kg,
                          flow_ready_min=m.flow_ready_min) for m in self.members])
        # 仅导出实际存在的特殊阶段，与各 demo 的可选字段保持一致。
        if "detection" in phases:
            result.update(detection_start_min=phases["detection"].start_min,
                          detection_work_min=phases["detection"].work_min)
        if "transport" in phases:
            result["transport_work_min"] = phases["transport"].work_min
        return result


@dataclass(frozen=True)
class SchedulePlan:
    """绑定原实例、状态身份和版本的完整试排计划。"""
    instance: object
    state_token: object  # 绑定原状态身份，克隆状态也必须重新试排
    state_version: int  # 计划生成之后若已有其他提交，当前计划即过期
    rule_version: str
    action: object
    tasks: Tuple[ScheduledTask, ...]
    # 附加预期采用只读嵌套映射，状态变更在提交时由任务重算。
    expected: object


@dataclass(frozen=True)
class PreviewResult:
    """试排结果，成功包含计划，失败包含 DecodeFailure 诊断。"""
    status: str
    plan: Optional[SchedulePlan] = None
    issue: Optional[DecodeFailure] = None


@dataclass(frozen=True)
class CommitReceipt:
    """提交后的版本和正式任务编号，供调用方追踪。"""
    state_version: int
    task_ids: Tuple[str, ...]
