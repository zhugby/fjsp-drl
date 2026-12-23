"""把常规、联合与可变成员批次候选编码到同一维度，不产生策略概率。"""
import torch
from torch import nn

from .hgnn import mlp
from .schema import (CANDIDATE_FEATURES, MEMBER_FEATURES, OM_FEATURES,
                     ActionEncoding, EncoderConfig)


def gather_roles(embeddings, indices):
    """不存在的角色用零向量，真实节点索引始终保留梯度。"""
    return embeddings[indices.clamp_min(0)] * (indices >= 0).unsqueeze(-1)


class CandidateActionEncoder(nn.Module):
    """三类动作使用独立投影，批次成员采用加权均值和最大池化。"""
    def __init__(self, schema, config=None):
        """成员 MLP 共享参数，成员顺序不进入任何位置编码。"""
        super().__init__()
        self.config = config or EncoderConfig()
        self.schema_key = schema.to_json()
        dim = self.config.hidden_dim
        self.pair_projection = mlp(len(OM_FEATURES), dim)
        self.numeric_projection = mlp(len(CANDIDATE_FEATURES), dim)
        self.member_projection = mlp(2 * dim + len(MEMBER_FEATURES), dim)
        self.regular_projection = mlp(5 * dim, dim)
        self.joint_projection = mlp(8 * dim, dim)
        self.batch_projection = mlp(5 * dim, dim)

    def forward(self, graph, candidates):
        """输出顺序和掩码与环境严格一致，拒绝不同状态版本的图候选混用。"""
        if (graph.schema_key != self.schema_key or candidates.schema_key != self.schema_key
                or graph.metadata != candidates.metadata):
            raise ValueError("图与候选的实例、版本或类别布局不同")
        count, dim = len(candidates.types), self.config.hidden_dim
        operation_roles = gather_roles(graph.operations, candidates.operation_indices)
        machine_roles = gather_roles(graph.machines, candidates.machine_indices)
        pair_roles = self.pair_projection(candidates.pair_features)
        numeric = self.numeric_projection(candidates.numeric)
        global_context = graph.global_embedding[candidates.graph_indices]
        regular = self.regular_projection(torch.cat(
            (operation_roles[:, 0], machine_roles[:, 0], pair_roles[:, 0], numeric, global_context), dim=-1))
        joint = self.joint_projection(torch.cat((
            operation_roles.flatten(1), machine_roles.flatten(1), pair_roles.flatten(1),
            numeric, global_context), dim=-1))
        members = self.member_projection(torch.cat((
            graph.operations[candidates.member_operations],
            self.pair_projection(candidates.member_pair_features), candidates.member_numeric), dim=-1))
        weights = candidates.member_numeric[:, MEMBER_FEATURES.index("batch_ratio")].unsqueeze(1)
        means = members.new_zeros((count, dim))
        means.index_add_(0, candidates.member_candidates, members * weights)
        # 只有批次候选存在成员；空组最后替换为零，避免无穷进入后续网络。
        maxima = members.new_full((count, dim), float("-inf"))
        index = candidates.member_candidates.unsqueeze(1).expand(-1, dim)
        maxima.scatter_reduce_(0, index, members, reduce="amax", include_self=True)
        maxima = torch.where(torch.isfinite(maxima), maxima, torch.zeros_like(maxima))
        batch = self.batch_projection(torch.cat((
            means, maxima, machine_roles[:, 0], numeric, global_context), dim=-1))
        output = torch.where((candidates.types == 0).unsqueeze(1), regular,
                             torch.where((candidates.types == 1).unsqueeze(1), joint, batch))
        return ActionEncoding(output, candidates.mask, candidates.metadata)
