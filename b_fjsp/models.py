"""业务实例的只读输入对象及诊断。"""
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Mapping, Optional, Tuple


@dataclass(frozen=True)
class BusinessRules:
    ball_detection_min: Decimal
    ball_detection_clock: str
    spray_first_start_enabled: bool
    spray_first_start_min: Decimal
    spray_change_min: Decimal
    spray_wash_min: Decimal
    spray_wash_threshold_kg: Decimal
    spray_pretreatment_waits_for_material: bool
    mixing_transport_step_kg: Decimal
    mixing_transport_step_min: Decimal
    mixing_transport_base_min: Decimal


@dataclass(frozen=True)
class ObjectiveConfig:
    alpha: Decimal
    beta: Decimal
    k1: Decimal
    k2: Decimal


@dataclass(frozen=True)
class InstanceConfig:
    instance_id: str
    name: str
    schedule_start: str
    timezone: str
    horizon_min: Decimal
    weight_step_kg: Decimal
    rule_version: str
    rules: BusinessRules
    objective: ObjectiveConfig


@dataclass(frozen=True)
class Job:
    job_id: str
    route_code: str
    material_code: str
    product_name: str
    material_type: str
    particle_grade: str


@dataclass(frozen=True)
class Operation:
    operation_id: str
    job_id: str
    seq_no: int
    operation_code: str
    required_qty_kg: Decimal
    material_ready_min: Decimal
    required_qty_units: int


@dataclass(frozen=True)
class Machine:
    machine_id: str
    machine_name: str
    machine_type: str
    batch_capacity_kg: Optional[Decimal] = None
    batch_capacity_units: Optional[int] = None


@dataclass(frozen=True)
class OperationMachineOption:
    operation_id: str
    machine_id: str
    intrinsic_setup_min: Decimal
    processing_mode: str
    post_process_min: Decimal
    post_process_clock: str
    fixed_processing_min: Optional[Decimal] = None
    rate_kg_per_hour: Optional[Decimal] = None


@dataclass(frozen=True)
class CalendarWindow:
    machine_id: str
    start_min: Decimal
    end_min: Decimal


@dataclass(frozen=True)
class MachineInitialState:
    machine_id: str
    available_min: Decimal
    last_material_code: Optional[str] = None
    last_material_type: Optional[str] = None
    last_particle_grade: Optional[str] = None
    qty_since_wash_kg: Optional[Decimal] = None
    last_wash_end_min: Optional[Decimal] = None
    is_clean_start: Optional[bool] = None


@dataclass(frozen=True)
class OperationInitialState:
    operation_id: str
    status: str
    flow_ready_min: Decimal
    machine_id: Optional[str] = None
    production_end_min: Optional[Decimal] = None


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    table: Optional[str] = None
    row_index: Optional[int] = None
    field: Optional[str] = None
    entity_ids: Optional[Mapping[str, str]] = None

    def to_dict(self):
        return dict(severity=self.severity, code=self.code, message=self.message,
                    table=self.table, row_index=self.row_index, field=self.field,
                    entity_ids=dict(self.entity_ids or {}))


@dataclass
class ValidationReport:
    issues: list = field(default_factory=list)

    @property
    def error_count(self):
        return sum(i.severity == "error" for i in self.issues)

    @property
    def warning_count(self):
        return sum(i.severity == "warning" for i in self.issues)

    @property
    def valid(self):
        return self.error_count == 0

    def to_dict(self):
        return dict(valid=self.valid, error_count=self.error_count,
                    warning_count=self.warning_count, issues=[i.to_dict() for i in self.issues])


class InstanceValidationError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__(f"实例输入校验失败，共 {report.error_count} 个错误")


@dataclass(frozen=True)
class BusinessInstance:
    config: InstanceConfig
    jobs_by_id: Mapping[str, Job]
    operations_by_id: Mapping[str, Operation]
    machines_by_id: Mapping[str, Machine]
    options_by_operation: Mapping[str, Tuple[OperationMachineOption, ...]]
    options_by_pair: Mapping[tuple, OperationMachineOption]
    calendars_by_machine: Mapping[str, Tuple[CalendarWindow, ...]]
    machine_initial_states_by_id: Mapping[str, MachineInitialState]
    operation_initial_states_by_id: Mapping[str, OperationInitialState]
    operations_by_job: Mapping[str, Tuple[Operation, ...]]
    predecessor_by_operation: Mapping[str, str]
    successor_by_operation: Mapping[str, str]
    pending_operation_ids: Tuple[str, ...]
    source_rows: Mapping[str, Mapping[object, int]]
    warnings: Tuple[ValidationIssue, ...]
