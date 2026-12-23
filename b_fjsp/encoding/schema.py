"""固定特征顺序、类别词表、缩放与稀疏张量对象；配置可随模型保存。"""
from dataclasses import dataclass, fields, replace
import json
import math

import torch

OP_FEATURES = (
    "route_position", "is_final", "is_joint", "required_weight", "allocated_weight",
    "remaining_weight", "covered_weight", "remaining_ratio", "material_ready",
    "ready", "ready_known", "latest_flow", "flow_known", "predecessor_done",
    "inventory", "in_progress", "unallocated", "partial", "allocated",
    "option_count", "min_processing", "mean_processing",
)
MACHINE_FEATURES = (
    "capacity", "is_batch", "available", "task_count", "occupation",
    "next_open", "next_window_length", "remaining_work", "window_known",
    "pending_neighbors", "pending_weight", "spray_applicable", "cumulative_weight",
    "wash_ratio", "last_wash_end", "wash_history_known",
)
OO_FEATURES = ("zero_wait", "remaining_ratio", "fully_allocated", "flow", "flow_known")
OM_FEATURES = (
    "setup", "reference_processing", "rate_mode", "detection", "post_process",
    "capacity", "reference_weight", "utilization", "available_minus_ready", "ready_known",
    "spray_applicable", "same_code", "same_material", "coarse_to_fine", "threshold_reached",
    "pretreatment", "edge_known",
)
GLOBAL_FEATURES = (
    "f1", "f2_contribution", "wash_count", "change_count", "change_time", "max_interval",
    "stage2", "f1_limit", "limit_known", "remaining_f1", "f1_tolerance", "f2_scale",
    "decision_step", "pending_empty",
)
CANDIDATE_FEATURES = (
    "trial_valid", "start", "production_end", "release", "flow",
    "effective_work", "occupation", "anchor", "anchor_known", "pretreatment",
    "transport", "weight", "member_count", "utilization", "delta_f1", "delta_f2",
    "is_wip", "is_mixing", "is_sinter",
)
MEMBER_FEATURES = ("weight", "original_ratio", "remaining_ratio", "batch_ratio",
                   "ready", "ready_known", "processing")
CATEGORY_FIELDS = {
    "operation": ("operation_code", "route_code", "material_type", "particle_grade", "product_name", "material_code"),
    "machine": ("machine_type", "material_type", "particle_grade", "material_code"),
}
RELATIONS = ("precedes", "succeeds", "processes", "eligible_on")


@dataclass(frozen=True)
class FeatureSchema:
    """词表 0 为缺失，1 为未知；缩放固定，推理时不扩展训练词表。"""
    vocabularies: tuple
    time_scale: float = 10000.0
    weight_scale: float = 12000.0
    count_scale: float = 100.0
    version: str = "business_encoding_v1"

    def __post_init__(self):
        """验证缩放及词表唯一性，避免索引漂移或除零。"""
        if self.version != "business_encoding_v1":
            raise ValueError("不支持的特征版本")
        for name in ("time_scale", "weight_scale", "count_scale"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise ValueError("特征缩放必须为正有限数值")
            try:
                value = float(value)
            except (ValueError, TypeError, OverflowError):
                raise ValueError("特征缩放必须为正有限数值") from None
            if not math.isfinite(value) or value <= 0:
                raise ValueError("特征缩放必须为正有限数值")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "vocabularies",
                           tuple((key, tuple(values)) for key, values in self.vocabularies))
        expected = set(CATEGORY_FIELDS["operation"] + CATEGORY_FIELDS["machine"])
        if {key for key, _ in self.vocabularies} != expected or len(self.vocabularies) != len(expected):
            raise ValueError("词表字段不完整或重复")
        for _, values in self.vocabularies:
            if tuple(values[:2]) != ("<PAD>", "<UNK>") or len(values) != len(set(values)):
                raise ValueError("词表须包含唯一的 PAD、UNK 及类别")

    @classmethod
    def fit(cls, training_instances, **scales):
        """只从明确传入的训练实例建立词表，验证入口可另建 demo 专用词表。"""
        names = set(CATEGORY_FIELDS["operation"] + CATEGORY_FIELDS["machine"])
        vocabulary = {name: set() for name in names}
        for instance in training_instances:
            for op in instance.operations_by_id.values():
                vocabulary["operation_code"].add(op.operation_code)
            for job in instance.jobs_by_id.values():
                for name in CATEGORY_FIELDS["operation"][1:]:
                    vocabulary[name].add(getattr(job, name))
            for machine in instance.machines_by_id.values():
                vocabulary["machine_type"].add(machine.machine_type)
            for state in instance.machine_initial_states_by_id.values():
                for name in ("material_type", "particle_grade", "material_code"):
                    value = getattr(state, "last_" + name)
                    if value is not None:
                        vocabulary[name].add(value)
        return cls(tuple((key, ("<PAD>", "<UNK>", *sorted(values - {"<PAD>", "<UNK>"})))
                         for key, values in sorted(vocabulary.items())), **scales)

    def category(self, field, value):
        """未知值固定映射到 UNK，缺失值映射到 PAD。"""
        if value is None:
            return 0
        values = dict(self.vocabularies)[field]
        return values.index(value) if value in values else 1

    def to_json(self):
        """保存词表、缩放和版本；此字符串也用作编码布局的一致性标识。"""
        return json.dumps(dict(vocabularies=self.vocabularies, time_scale=self.time_scale,
                               weight_scale=self.weight_scale, count_scale=self.count_scale,
                               version=self.version), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, content):
        """从已保存配置恢复同样的类别索引和数值口径。"""
        data = json.loads(content)
        data["vocabularies"] = tuple((key, tuple(values)) for key, values in data["vocabularies"])
        return cls(**data)


@dataclass(frozen=True)
class EncoderConfig:
    """网络维度与层数，默认两层、128 维、无随机丢弃。"""
    hidden_dim: int = 128
    layers: int = 2
    category_dim: int = 8

    def __post_init__(self):
        """网络规模必须使用正整数。"""
        for value in (self.hidden_dim, self.layers, self.category_dim):
            if type(value) is not int or value <= 0:
                raise ValueError("编码维度和层数必须为正整数")


@dataclass(frozen=True)
class GraphMetadata:
    """追踪每张图的实例、状态版本及本地 ID 顺序。"""
    instance_id: str
    state_version: int
    operation_ids: tuple
    machine_ids: tuple
    candidate_ids: tuple


@dataclass(frozen=True)
class EdgeInput:
    """一类关系的源目标索引及多维边特征，index 形状为 [2,E]。"""
    index: torch.Tensor
    features: torch.Tensor

    def to(self, device):
        """保持拓扑和特征在同一设备。"""
        return EdgeInput(self.index.to(device), self.features.to(device))


@dataclass(frozen=True)
class GraphInput:
    """批量图以不相交节点拼接，graph 索引用于分图池化。"""
    operation_numeric: torch.Tensor
    operation_categories: torch.Tensor
    machine_numeric: torch.Tensor
    machine_categories: torch.Tensor
    operation_graph: torch.Tensor
    machine_graph: torch.Tensor
    pending_mask: torch.Tensor
    context: torch.Tensor
    edges: dict
    metadata: tuple
    schema_key: str

    def to(self, device):
        """整体搬移张量，保留标识及类别布局。"""
        updates = {f.name: getattr(self, f.name).to(device) for f in fields(self)
                   if isinstance(getattr(self, f.name), torch.Tensor)}
        updates["edges"] = {key: edge.to(device) for key, edge in self.edges.items()}
        return replace(self, **updates)


@dataclass(frozen=True)
class CandidateInput:
    """候选角色索引及扁平成员集合，-1 表示该角色不存在。"""
    types: torch.Tensor
    operation_indices: torch.Tensor
    machine_indices: torch.Tensor
    pair_features: torch.Tensor
    numeric: torch.Tensor
    graph_indices: torch.Tensor
    mask: torch.Tensor
    member_operations: torch.Tensor
    member_candidates: torch.Tensor
    member_numeric: torch.Tensor
    member_pair_features: torch.Tensor
    metadata: tuple
    schema_key: str

    def to(self, device):
        """整体搬移候选及成员索引，保证后续 gather 不跨设备。"""
        return replace(self, **{f.name: getattr(self, f.name).to(device) for f in fields(self)
                                if isinstance(getattr(self, f.name), torch.Tensor)})


@dataclass(frozen=True)
class EncodingInput:
    """同一观察生成的图与候选，可统一搬移到 CPU 或加速设备。"""
    graph: GraphInput
    candidates: CandidateInput

    def to(self, device):
        """返回目标设备上的新输入对象。"""
        return EncodingInput(self.graph.to(device), self.candidates.to(device))


@dataclass(frozen=True)
class GraphEncoding:
    """HGNN 输出保留状态元数据，候选编码据此拒绝版本混用。"""
    operations: torch.Tensor
    machines: torch.Tensor
    global_embedding: torch.Tensor
    metadata: tuple
    schema_key: str


@dataclass(frozen=True)
class ActionEncoding:
    """同维度候选表示，掩码与输入候选 ID 顺序原样传递。"""
    embeddings: torch.Tensor
    mask: torch.Tensor
    metadata: tuple
