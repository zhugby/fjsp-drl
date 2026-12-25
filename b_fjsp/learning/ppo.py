"""裁剪 PPO 更新，固定旧统计与价值目标，数值失败时回滚整个更新。"""
from copy import deepcopy
from dataclasses import dataclass
import math

import torch

from ..encoding import collate_encoding_inputs
from .rollout import compute_gae


@dataclass(frozen=True)
class PPOConfig:
    """训练超参数，gamma=1 保持当前未折扣业务目标。"""
    learning_rate: float = 0.0002
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 64

    def __post_init__(self):
        """约束分母、裁剪范围及迭代次数，拒绝布尔和非有限配置。"""
        for name in ("learning_rate", "gamma", "gae_lambda", "clip_epsilon",
                     "value_coef", "entropy_coef", "max_grad_norm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} 必须为有限数值")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0:
            raise ValueError("学习率和梯度范数上限必须为正")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_epsilon < 1:
            raise ValueError("折扣、GAE 或 PPO 裁剪范围无效")
        if self.value_coef < 0 or self.entropy_coef < 0:
            raise ValueError("损失系数不得为负")
        for value in (self.epochs, self.minibatch_size):
            if type(value) is not int or value <= 0:
                raise ValueError("更新轮数和批大小必须为正整数")


@dataclass(frozen=True)
class LossTerms:
    """可微分总损失及用于日志的各项诊断。"""
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    approx_kl: torch.Tensor
    clip_fraction: torch.Tensor


def clipped_loss(new_log_probs, old_log_probs, advantages, values, targets, entropies, config):
    """按固定旧概率计算裁剪目标，熵只包含合法动作分布。"""
    difference = new_log_probs - old_log_probs
    ratio = difference.exp()
    policy = -torch.minimum(ratio * advantages,
                            ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantages).mean()
    value = 0.5 * (values - targets).square().mean()
    entropy = entropies.mean()
    total = policy + config.value_coef * value - config.entropy_coef * entropy
    return LossTerms(total, policy, value, entropy, ((ratio - 1) - difference).mean(),
                     ((ratio - 1).abs() > config.clip_epsilon).float().mean())


class PPOUpdater:
    """一次 rollout 只允许更新一次，失败恢复模型、优化器和随机状态。"""
    def __init__(self, policy, config=None, *, stage="stage1"):
        """优化器绑定奖励阶段，覆盖共享编码和两个头的全部参数。"""
        if stage not in ("stage1", "stage2"):
            raise ValueError("PPO 更新阶段无效")
        self.stage = stage
        self.policy = policy
        self.config = config or PPOConfig()
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=self.config.learning_rate)
        self.update_count = 0
        self.sample_count = 0

    def update(self, rollout):
        """重新编码原候选快照，按 minibatch 多轮优化并汇总加权日志。"""
        if rollout.policy_version != self.update_count:
            raise ValueError("rollout 策略版本过期，拒绝重复使用")
        transitions = rollout.transitions
        if any(t.stage != self.stage for t in transitions):
            raise ValueError("rollout 奖励阶段与 PPO 更新器不一致")
        advantages = compute_gae(transitions, self.config.gamma, self.config.gae_lambda)
        raw = advantages.advantages
        normalized = (raw - raw.mean()) / (raw.std(unbiased=False) + 1e-8)
        old_log = torch.tensor([t.old_log_prob for t in transitions], device=self.policy.device)
        targets = advantages.value_targets.to(self.policy.device)
        normalized = normalized.to(self.policy.device)
        backup_model = deepcopy(self.policy.state_dict())
        backup_optimizer = deepcopy(self.optimizer.state_dict())
        random_state = torch.get_rng_state()
        device_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        totals = dict(policy_loss=0.0, value_loss=0.0, entropy=0.0, approx_kl=0.0,
                      clip_fraction=0.0, grad_norm=0.0)
        total_weight = 0
        was_training = self.policy.training
        self.policy.train()
        try:
            for _ in range(self.config.epochs):
                order = torch.randperm(len(transitions)).tolist()
                for start in range(0, len(order), self.config.minibatch_size):
                    indices = order[start:start + self.config.minibatch_size]
                    inputs = collate_encoding_inputs([transitions[i].encoded_input for i in indices])
                    actions = [transitions[i].action_index for i in indices]
                    evaluation = self.policy.evaluate_actions(inputs, actions)
                    chosen = torch.tensor(indices, device=self.policy.device)
                    terms = clipped_loss(evaluation.log_probs, old_log[chosen], normalized[chosen],
                                         evaluation.values, targets[chosen], evaluation.entropies, self.config)
                    if not all(torch.isfinite(getattr(terms, name)).all() for name in terms.__dataclass_fields__):
                        raise FloatingPointError("PPO 损失或概率比出现非有限值")
                    self.optimizer.zero_grad(set_to_none=True)
                    terms.total.backward()
                    norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm,
                                                          error_if_nonfinite=True)
                    self.optimizer.step()
                    if not all(torch.isfinite(p).all() for p in self.policy.parameters()):
                        raise FloatingPointError("优化器生成非有限参数")
                    weight = len(indices)
                    values = (terms.policy, terms.value, terms.entropy, terms.approx_kl, terms.clip_fraction, norm)
                    for key, value in zip(totals, values):
                        totals[key] += float(value.detach()) * weight
                    total_weight += weight
        except Exception:
            # 整次更新原子回滚，避免早期 minibatch 成功、后续失败后留下半次更新。
            self.policy.load_state_dict(backup_model)
            self.optimizer.load_state_dict(backup_optimizer)
            self.optimizer.zero_grad(set_to_none=True)
            self.policy.train(was_training)
            torch.set_rng_state(random_state)
            if device_states is not None:
                torch.cuda.set_rng_state_all(device_states)
            raise
        self.update_count += 1
        self.sample_count += len(transitions)
        return dict(update=self.update_count, samples=self.sample_count,
                    advantage_mean=float(raw.mean()), advantage_std=float(raw.std(unbiased=False)),
                    target_mean=float(advantages.value_targets.mean()),
                    target_std=float(advantages.value_targets.std(unbiased=False)),
                    **{key: value / total_weight for key, value in totals.items()})
