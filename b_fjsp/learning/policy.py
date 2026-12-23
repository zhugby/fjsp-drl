"""业务 Actor-Critic，合法候选内建立分类分布，支持可变候选数量。"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from ..encoding import BusinessHGNN, CandidateActionEncoder, EncoderConfig


@dataclass(frozen=True)
class PolicyConfig:
    """Actor 和 Critic 的中间层维度。"""
    head_hidden_dim: int = 64

    def __post_init__(self):
        """拒绝无效网络规模。"""
        if type(self.head_hidden_dim) is not int or self.head_hidden_dim <= 0:
            raise ValueError("策略头维度必须为正整数")


@dataclass(frozen=True)
class PolicyOutput:
    """扁平候选 logits 与逐图状态价值，保留候选所属图及掩码。"""
    logits: torch.Tensor
    values: torch.Tensor
    mask: torch.Tensor
    graph_indices: torch.Tensor
    metadata: tuple


@dataclass(frozen=True)
class ActionDecision:
    """采样时标量统计，动作下标始终对应原观察的完整候选列表。"""
    action_index: int
    candidate_id: str
    log_prob: float
    entropy: float
    value: float


@dataclass(frozen=True)
class ActionEvaluation:
    """PPO 更新所需的可微分动作概率、熵和价值。"""
    log_probs: torch.Tensor
    entropies: torch.Tensor
    values: torch.Tensor


class NoAvailableAction(ValueError):
    """当前图没有合法候选，调用方应检查环境结束信息。"""


def legal_distribution(output, graph_index):
    """压缩到合法位置后归一化，避免全假 softmax 和无效位置的无穷运算。"""
    positions = (output.graph_indices == graph_index).nonzero(as_tuple=True)[0]
    legal_local = output.mask[positions].nonzero(as_tuple=True)[0]
    if not len(legal_local):
        raise NoAvailableAction("当前观察没有可选动作")
    logits = output.logits[positions[legal_local]]
    if not torch.isfinite(logits).all():
        raise FloatingPointError("合法候选 logits 含非有限值")
    return legal_local, Categorical(logits=logits)


class BusinessActorCritic(nn.Module):
    """HGNN、候选编码器及两个策略头共同训练。"""
    def __init__(self, schema, encoder_config=None, policy_config=None):
        """保存建模配置，供 checkpoint 重建同样的网络。"""
        super().__init__()
        self.schema = schema
        self.encoder_config = encoder_config or EncoderConfig()
        self.policy_config = policy_config or PolicyConfig()
        self.graph_encoder = BusinessHGNN(schema, self.encoder_config)
        self.action_encoder = CandidateActionEncoder(schema, self.encoder_config)
        dim, hidden = self.encoder_config.hidden_dim, self.policy_config.head_hidden_dim
        self.actor = nn.Sequential(nn.Linear(dim, hidden), nn.ELU(), nn.Linear(hidden, 1))
        self.critic = nn.Sequential(nn.Linear(dim, hidden), nn.ELU(), nn.Linear(hidden, 1))
        # 初始 logits 保持较小，初期探索不会被随机尺度主导。
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    @property
    def device(self):
        """推断当前模型设备，采样与更新统一使用此设备。"""
        return next(self.parameters()).device

    def forward(self, encoded_input):
        """输出原候选顺序的 logits；合法性仅由输入掩码确定。"""
        graph = self.graph_encoder(encoded_input.graph)
        actions = self.action_encoder(graph, encoded_input.candidates)
        values = self.critic(graph.global_embedding).squeeze(-1)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Critic 输出非有限值")
        return PolicyOutput(self.actor(actions.embeddings).squeeze(-1), values, actions.mask,
                            encoded_input.candidates.graph_indices, actions.metadata)

    def value(self, encoded_input):
        """空候选及截断观察也能估值，无需执行动作编码。"""
        graph = self.graph_encoder(encoded_input.graph)
        values = self.critic(graph.global_embedding).squeeze(-1)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Critic 输出非有限值")
        return values

    @torch.no_grad()
    def act(self, encoded_input, *, deterministic=False):
        """单图采样或取最大概率，返回映射回原候选列表的动作。"""
        if len(encoded_input.graph.metadata) != 1:
            raise ValueError("act 接收单图，批量动作使用 evaluate_actions 重评估")
        output = self(encoded_input.to(self.device))
        legal, distribution = legal_distribution(output, 0)
        chosen = distribution.logits.argmax() if deterministic else distribution.sample()
        local = int(legal[chosen].item())
        return ActionDecision(local, output.metadata[0].candidate_ids[local],
                              float(distribution.log_prob(chosen)), float(distribution.entropy()),
                              float(output.values[0]))

    def evaluate_actions(self, encoded_input, action_indices):
        """按每图的局部原始下标重评估，轨迹动作被屏蔽时明确拒绝。"""
        output = self(encoded_input.to(self.device))
        indices = torch.as_tensor(action_indices, device=self.device)
        if indices.dtype != torch.long or indices.shape != (len(output.metadata),):
            raise ValueError("动作须为每图一个 int64 下标")
        log_probs, entropies = [], []
        for graph_index, action in enumerate(indices):
            legal, distribution = legal_distribution(output, graph_index)
            matched = (legal == action).nonzero(as_tuple=True)[0]
            if len(matched) != 1:
                raise ValueError("保存的动作越界或被原掩码屏蔽")
            log_probs.append(distribution.log_prob(matched[0]))
            entropies.append(distribution.entropy())
        return ActionEvaluation(torch.stack(log_probs), torch.stack(entropies), output.values)
