"""把内部排程转换成只读结构化观察，候选观察不暴露可提交计划与状态身份。"""
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from .rewards import ObjectiveValues, projected_objectives


@dataclass(frozen=True)
class OperationObservation:
    """原工序数量与就绪信息，前序未全排时 ready_min 为 None。"""
    operation_id: str
    required_qty_units: int
    allocated_qty_units: int
    remaining_qty_units: int
    initial_covered_qty_units: int
    predecessor_fully_allocated: bool
    ready_min: Optional[Decimal]
    latest_flow_ready_min: Optional[Decimal]
    scope: str


@dataclass(frozen=True)
class MachineObservation:
    """设备序列末端状态，占机累计包含停班自然时间。"""
    machine_id: str
    available_min: Decimal
    task_count: int
    occupation_min: Decimal
    last_material_code: Optional[str]
    last_material_type: Optional[str]
    last_particle_grade: Optional[str]
    qty_since_wash_kg: Optional[Decimal]
    last_wash_end_min: Optional[Decimal]


@dataclass(frozen=True)
class CandidateObservation:
    """策略可见的动作摘要、任务时间和预计目标增量，失败候选保留规则码。"""
    candidate_id: str
    action_type: str
    action: object
    status: str
    tasks: tuple
    delta_f1: Optional[Decimal]
    delta_f2: Optional[Decimal]
    failure_code: Optional[str]
    sources: tuple = ()


@dataclass(frozen=True)
class SchedulingObservation:
    """同一状态版本下的完整观察；元组与冻结对象避免外部修改运行状态。"""
    instance_id: str
    state_version: int
    decision_step: int
    stage: str
    f1_limit: Optional[Decimal]
    f1_tolerance: Decimal
    f2_scale: Decimal
    episode_status: str
    operations: tuple
    machines: tuple
    objectives: ObjectiveValues
    candidates: tuple
    action_mask: tuple


def build_observation(instance, state, batch, values, decision_step, reward_config, status):
    """由快照构造观察，保留未来就绪信息，不引入随决策递增的物理时钟。"""
    data = state.snapshot()
    operations = []
    for opid, op in sorted(instance.operations_by_id.items()):
        pred = instance.predecessor_by_operation.get(opid)
        predecessor_done = pred is None or data["remaining"][pred] == 0
        ready = None
        if predecessor_done:
            ready = max(op.material_ready_min, data["flow"][pred]) if pred else op.material_ready_min
        initial = instance.operation_initial_states_by_id.get(opid)
        operations.append(OperationObservation(
            opid, op.required_qty_units, 0 if initial else op.required_qty_units - data["remaining"][opid],
            data["remaining"][opid], op.required_qty_units if initial else 0,
            predecessor_done, ready, data["flow"].get(opid),
            initial.status if initial else "pending"))
    machines = []
    for mid, machine in sorted(data["machines"].items()):
        tasks = [t for t in data["tasks"] if t.machine_id == mid]
        machines.append(MachineObservation(
            mid, machine["available_min"], len(tasks),
            sum((t.release_min - t.occupation_start_min for t in tasks), Decimal(0)),
            machine.get("last_material_code"), machine.get("last_material_type"),
            machine.get("last_particle_grade"), machine.get("qty_since_wash_kg"),
            machine.get("last_wash_end_min")))
    candidates = []
    for candidate in batch.candidates if batch else ():
        projected = projected_objectives(instance, data, values, candidate.plan) if candidate.plan else None
        candidates.append(CandidateObservation(
            candidate.candidate_id, candidate.action_type, candidate.action, candidate.status,
            candidate.plan.tasks if candidate.plan else (),
            projected.f1 - values.f1 if projected else None,
            projected.f2_contribution - values.f2_contribution if projected else None,
            candidate.issue.code if candidate.issue else None, candidate.sources))
    return SchedulingObservation(
        instance.config.instance_id, state.version, decision_step, reward_config.stage,
        reward_config.baseline.f1_limit if reward_config.baseline else None,
        reward_config.f1_tolerance, reward_config.f2_scale, status, tuple(operations), tuple(machines), values, tuple(candidates), batch.mask if batch else ())
