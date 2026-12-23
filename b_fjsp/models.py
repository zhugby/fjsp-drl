"""业务实例的只读输入对象及诊断。"""
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Mapping, Optional, Tuple


@dataclass(frozen=True)
class BusinessRules:
    """实例声明的检测、换洗、齐套和转运规则参数。"""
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
    """第一层目标的权重与固定归一化基准。"""
    alpha: Decimal
    beta: Decimal
    k1: Decimal
    k2: Decimal


@dataclass(frozen=True)
class InstanceConfig:
    """实例身份、业务时间原点、重量精度和规则配置。"""
    instance_id: str
    name: str
    schedule_start: str
    timezone: str
    horizon_min: Decimal
    weight_step_kg: Decimal
    rule_version: str
    # 规则与目标也冻结为数据类，防止实例加载后被运行状态改写。
    rules: BusinessRules
    objective: ObjectiveConfig


@dataclass(frozen=True)
class Job:
    """原始工单及产品属性，路线和合批判断以这些属性为依据。"""
    job_id: str
    route_code: str
    material_code: str
    product_name: str
    material_type: str
    particle_grade: str


@dataclass(frozen=True)
class Operation:
    """原工单的一道工序，同时保存 kg 数量与整数刻度数量。"""
    operation_id: str
    job_id: str
    seq_no: int
    operation_code: str
    required_qty_kg: Decimal
    material_ready_min: Decimal
    required_qty_units: int  # required_qty_kg / weight_step_kg，精确整数


@dataclass(frozen=True)
class Machine:
    """设备基础信息，批处理设备额外保存有效重量容量。"""
    machine_id: str
    machine_name: str
    machine_type: str
    batch_capacity_kg: Optional[Decimal] = None
    batch_capacity_units: Optional[int] = None  # 与工序数量使用同一刻度


@dataclass(frozen=True)
class OperationMachineOption:
    """某道工序在一台候选设备上的前置、生产和后置参数。"""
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
    """设备可推进作业的一个左闭右开窗口。"""
    machine_id: str
    start_min: Decimal
    end_min: Decimal


@dataclass(frozen=True)
class MachineInitialState:
    """本轮首个新任务之前的设备释放时刻及喷雾历史。"""
    machine_id: str
    available_min: Decimal
    last_material_code: Optional[str] = None
    last_material_type: Optional[str] = None
    last_particle_grade: Optional[str] = None
    qty_since_wash_kg: Optional[Decimal] = None
    last_wash_end_min: Optional[Decimal] = None  # None 表示缺少可信历史
    is_clean_start: Optional[bool] = None


@dataclass(frozen=True)
class OperationInitialState:
    """库存覆盖或在制工序的确定时间边界。"""
    operation_id: str
    status: str
    flow_ready_min: Decimal
    machine_id: Optional[str] = None
    production_end_min: Optional[Decimal] = None


@dataclass(frozen=True)
class ValidationIssue:
    """一条诊断，携带严重程度、规则码以及原始表行字段位置。"""
    severity: str
    code: str
    message: str
    table: Optional[str] = None
    row_index: Optional[int] = None
    field: Optional[str] = None
    entity_ids: Optional[Mapping[str, str]] = None

    def to_dict(self):
        """转换为可直接输出 JSON 的普通字典。"""
        return dict(severity=self.severity, code=self.code, message=self.message,
                    table=self.table, row_index=self.row_index, field=self.field,
                    entity_ids=dict(self.entity_ids or {}))


@dataclass
class ValidationReport:
    """汇总输入诊断，警告允许继续加载，错误阻止加载。"""
    issues: list = field(default_factory=list)

    @property
    def error_count(self):
        """统计阻止加载的错误条数。"""
        return sum(i.severity == "error" for i in self.issues)

    @property
    def warning_count(self):
        """统计允许继续加载的警告条数。"""
        return sum(i.severity == "warning" for i in self.issues)

    @property
    def valid(self):
        """只有不存在错误时才允许构建标准实例。"""
        return self.error_count == 0

    def to_dict(self):
        """转换为可直接输出 JSON 的普通字典。"""
        return dict(valid=self.valid, error_count=self.error_count,
                    warning_count=self.warning_count, issues=[i.to_dict() for i in self.issues])


class InstanceValidationError(ValueError):
    """加载失败异常，保留完整报告供界面或调用方展示。"""
    def __init__(self, report):
        """保存完整校验报告，并提供简短异常说明。"""
        self.report = report
        super().__init__(f"实例输入校验失败，共 {report.error_count} 个错误")


@dataclass(frozen=True)
class BusinessInstance:
    """校验后的只读实例及查询索引，动态排程状态另行创建。"""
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
    source_rows: Mapping[str, Mapping[object, int]]  # 表名 → 记录键 → 原始数组下标
    warnings: Tuple[ValidationIssue, ...]
