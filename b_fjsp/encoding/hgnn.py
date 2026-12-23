"""纯 PyTorch 稀疏异构消息传递，关系内均值聚合后残差更新。"""
import torch
from torch import nn

from .schema import (CATEGORY_FIELDS, GLOBAL_FEATURES, MACHINE_FEATURES, OM_FEATURES,
                     OO_FEATURES, OP_FEATURES, RELATIONS, EncoderConfig, GraphEncoding)


def mean_pool(values, indices, count):
    """按图或目标节点求均值，空组返回零向量。"""
    sums = values.new_zeros((count, values.shape[-1]))
    sums.index_add_(0, indices, values)
    sizes = values.new_zeros(count)
    sizes.index_add_(0, indices, values.new_ones(len(indices)))
    return sums / sizes.clamp_min(1).unsqueeze(1)


def mlp(input_dim, output_dim):
    """统一使用两层可读 MLP，编码层无需输出策略概率。"""
    return nn.Sequential(nn.Linear(input_dim, output_dim), nn.ELU(), nn.Linear(output_dim, output_dim))


class NodeProjection(nn.Module):
    """数值与各类别嵌入拼接，映射到统一隐藏维度。"""
    def __init__(self, schema, kind, numeric_dim, config):
        """PAD 类别使用零嵌入，UNK 保持可学习。"""
        super().__init__()
        names = CATEGORY_FIELDS[kind]
        vocab = dict(schema.vocabularies)
        self.embeddings = nn.ModuleList(
            nn.Embedding(len(vocab[name]), config.category_dim, padding_idx=0) for name in names)
        self.project = mlp(numeric_dim + len(names) * config.category_dim, config.hidden_dim)

    def forward(self, numeric, categories):
        """各类别独立查表，ID 本身不被视为有大小关系的连续值。"""
        embedded = [layer(categories[:, i]) for i, layer in enumerate(self.embeddings)]
        return self.project(torch.cat([numeric, *embedded], dim=-1))


class HeterogeneousLayer(nn.Module):
    """四类关系分别传消息，工序与设备分别组合自身和邻居信息。"""
    def __init__(self, dim):
        """前后序与加工边使用不同参数，显式保留关系方向。"""
        super().__init__()
        self.messages = nn.ModuleDict({
            relation: mlp(dim + (len(OO_FEATURES) if relation in ("precedes", "succeeds")
                                else len(OM_FEATURES)), dim) for relation in RELATIONS})
        self.operation_update = mlp(4 * dim, dim)
        self.machine_update = mlp(2 * dim, dim)
        self.operation_norm = nn.LayerNorm(dim)
        self.machine_norm = nn.LayerNorm(dim)

    def forward(self, operations, machines, edges):
        """所有关系基于本层输入同步计算，避免遍历顺序影响消息。"""
        aggregated = {}
        for relation, message in self.messages.items():
            edge = edges[relation]
            source = machines if relation == "eligible_on" else operations
            target_count = len(machines) if relation == "processes" else len(operations)
            messages = message(torch.cat((source[edge.index[0]], edge.features), dim=-1))
            aggregated[relation] = mean_pool(messages, edge.index[1], target_count)
        op_update = self.operation_update(torch.cat(
            (operations, aggregated["precedes"], aggregated["succeeds"], aggregated["eligible_on"]), dim=-1))
        machine_update = self.machine_update(torch.cat((machines, aggregated["processes"]), dim=-1))
        return self.operation_norm(operations + op_update), self.machine_norm(machines + machine_update)


class BusinessHGNN(nn.Module):
    """输出工序、设备及逐图全局表示，支持不同规模图的稀疏批量编码。"""
    def __init__(self, schema, config=None):
        """固定特征布局和类别词表，推理时禁止替换索引含义。"""
        super().__init__()
        self.config = config or EncoderConfig()
        self.schema_key = schema.to_json()
        self.operation_projection = NodeProjection(schema, "operation", len(OP_FEATURES), self.config)
        self.machine_projection = NodeProjection(schema, "machine", len(MACHINE_FEATURES), self.config)
        self.layers = nn.ModuleList(HeterogeneousLayer(self.config.hidden_dim) for _ in range(self.config.layers))
        self.context_projection = mlp(len(GLOBAL_FEATURES), self.config.hidden_dim)
        self.global_projection = mlp(4 * self.config.hidden_dim, self.config.hidden_dim)

    def forward(self, graph):
        """全局表示包含全部节点、待排节点与阶段目标上下文。"""
        if graph.schema_key != self.schema_key:
            raise ValueError("图特征布局与模型不匹配")
        operations = self.operation_projection(graph.operation_numeric, graph.operation_categories)
        machines = self.machine_projection(graph.machine_numeric, graph.machine_categories)
        for layer in self.layers:
            operations, machines = layer(operations, machines, graph.edges)
        count = len(graph.metadata)
        pooled = torch.cat((
            mean_pool(operations, graph.operation_graph, count),
            mean_pool(operations[graph.pending_mask], graph.operation_graph[graph.pending_mask], count),
            mean_pool(machines, graph.machine_graph, count),
            self.context_projection(graph.context)), dim=-1)
        return GraphEncoding(operations, machines, self.global_projection(pooled),
                             graph.metadata, graph.schema_key)
