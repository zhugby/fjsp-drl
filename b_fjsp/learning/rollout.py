"""轨迹快照、环境采样及 GAE，显式区分 bootstrap 和跨回合递推。"""
from dataclasses import dataclass, fields, is_dataclass, replace
import math
from time import monotonic

import torch

from ..encoding import build_encoding_input, build_graph_template
from ..environment import BusinessSchedulingEnv


def snapshot_input(value):
    """递归保存脱离计算图的 CPU 副本，后续环境或张量修改不影响旧轨迹。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if is_dataclass(value):
        return replace(value, **{f.name: snapshot_input(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, dict):
        return {k: snapshot_input(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(snapshot_input(v) for v in value)
    return value


@dataclass(frozen=True)
class Transition:
    """一次真实提交，旧统计作为常数，后继价值在 reset 前计算。"""
    encoded_input: object
    action_index: int
    candidate_id: str
    old_log_prob: float
    old_value: float
    reward: float
    next_value: float
    terminated: bool
    truncated: bool
    bootstrap_allowed: bool
    episode_id: int
    stage: str

    def __post_init__(self):
        """验证轨迹边界与动作身份，尽早发现候选错位或非有限奖励。"""
        if not all(math.isfinite(v) for v in
                   (self.old_log_prob, self.old_value, self.reward, self.next_value)):
            raise ValueError("轨迹标量必须有限")
        if self.terminated and (self.truncated or self.bootstrap_allowed):
            raise ValueError("真实终止不能截断或 bootstrap")
        if not self.bootstrap_allowed and self.next_value != 0:
            raise ValueError("禁止 bootstrap 时后继价值必须为零")
        if self.stage not in ("stage1", "stage2"):
            raise ValueError("轨迹阶段无效")
        candidates = self.encoded_input.candidates
        if (len(candidates.metadata) != 1 or type(self.action_index) is not int or
                not 0 <= self.action_index < len(candidates.mask) or not candidates.mask[self.action_index]):
            raise ValueError("轨迹动作不属于合法单图候选")
        if candidates.metadata[0].candidate_ids[self.action_index] != self.candidate_id:
            raise ValueError("轨迹动作 ID 与下标不一致")


@dataclass(frozen=True)
class Rollout:
    """同一策略版本、同一奖励阶段采集的一批转移。"""
    transitions: tuple
    policy_version: int
    episodes: tuple = ()


@dataclass(frozen=True)
class Advantages:
    """未标准化优势及固定价值目标，更新期间保持不变。"""
    advantages: torch.Tensor
    value_targets: torch.Tensor


def compute_gae(transitions, gamma=1.0, gae_lambda=0.95):
    """截断可以补价值，但优势不会跨回合或跨 rollout 边界传播。"""
    if not transitions:
        raise ValueError("不能对空轨迹计算 GAE")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma 和 lambda 须在 [0,1]")
    if len({t.stage for t in transitions}) != 1:
        raise ValueError("一个 rollout 不能混合奖励阶段")
    result = [0.0] * len(transitions)
    following = 0.0
    for index in range(len(transitions) - 1, -1, -1):
        current = transitions[index]
        continuous = (index + 1 < len(transitions) and not current.terminated and not current.truncated
                      and current.episode_id == transitions[index + 1].episode_id)
        delta = current.reward + gamma * current.next_value - current.old_value
        following = delta + gamma * gae_lambda * following * continuous
        result[index] = following
    advantages = torch.tensor(result, dtype=torch.float32)
    targets = advantages + torch.tensor([t.old_value for t in transitions], dtype=torch.float32)
    if not torch.isfinite(advantages).all() or not torch.isfinite(targets).all():
        raise FloatingPointError("优势或价值目标超出训练浮点范围")
    return Advantages(advantages, targets)


class RolloutCollector:
    """轮转训练实例，保留 rollout 间的环境状态，失败初始化次数有明确上限。"""
    def __init__(self, policy, instances, reward_configs, candidate_config, episode_config,
                 *, cursor=0, episode_id=0, max_empty_episodes=32):
        """图模板按实例复用，采样器仅使用原始观察特征。"""
        if not instances or max_empty_episodes <= 0:
            raise ValueError("训练实例不能为空，失败重试上限须为正")
        self.policy = policy
        self.instances = tuple(instances)
        self.reward_configs = reward_configs
        self.candidate_config = candidate_config
        self.episode_config = episode_config
        self.cursor = cursor
        self.episode_id = episode_id
        self.max_empty_episodes = max_empty_episodes
        self.templates = {i.config.instance_id: build_graph_template(i, policy.schema) for i in instances}
        self.env = None
        self.observation = None
        self.info = None

    def restart(self):
        """丢弃未完回合，checkpoint 恢复或最佳模型切换后从新回合开始。"""
        self.env = self.observation = self.info = None

    def _summary(self):
        """回合日志只保留统计和独立指标，避免存储整个可变运行状态。"""
        return dict(instance_id=self.env.instance.config.instance_id,
                    stage=self.reward_configs[self.env.instance.config.instance_id].stage,
                    status=self.info["episode_status"], steps=self.info["decision_step"],
                    cumulative_reward=float(self.info["cumulative_reward"]),
                    metrics=self.info["final_metrics"], episode_id=self.episode_id,
                    elapsed_seconds=monotonic() - self._episode_started,
                    partial_f1=self.observation.objectives.f1,
                    f2_contribution=self.observation.objectives.f2_contribution,
                    f1_limit=self.observation.f1_limit,
                    remaining_qty_kg=self.info["remaining_qty_kg"],
                    candidate_diagnostics=self.info["candidate_diagnostics"],
                    independent_valid=bool(self.info["validation_report"] and self.info["validation_report"].valid),
                    **self._episode_stats)

    def _start(self, summaries):
        """切换实例并跳过无动作初始化；持续失败时停止而不空转。"""
        for _ in range(self.max_empty_episodes):
            instance = self.instances[self.cursor % len(self.instances)]
            self.cursor += 1
            self.episode_id += 1
            self.env = BusinessSchedulingEnv(instance, candidate_config=self.candidate_config,
                                             reward_config=self.reward_configs[instance.config.instance_id],
                                             episode_config=self.episode_config)
            self._episode_started = monotonic()
            self._episode_stats = dict(objective_reward=0.0, failure_reward=0.0, f1_violation_reward=0.0,
                                       stage2_mode=self.env.reward_config.stage2_mode,
                                       candidate_total=0, feasible_total=0, truncated_budget_steps=0,
                                       target_masked_total=0, physical_feasible_total=0,
                                       effective_failure_penalty=str(self.env.reward_config.failure_penalty))
            self.observation, self.info = self.env.reset(seed=self.episode_id)
            if self.info["action_available"]:
                return
            summaries.append(self._summary())
        raise RuntimeError("连续初始化无可用动作，请检查候选诊断及回合预算")

    def _encode(self):
        """图输入来自当前原观察，模型更新会重新计算嵌入。"""
        instance = self.env.instance
        return build_encoding_input(instance, self.observation,
                                    self.templates[instance.config.instance_id], self.policy.schema)

    def collect(self, steps, *, policy_version):
        """仅记录真实提交，超时前未提交的动作不产生伪造 PPO 样本。"""
        if type(steps) is not int or steps <= 0:
            raise ValueError("采样步数须为正整数")
        transitions, summaries = [], []
        empty_steps = 0
        self.policy.eval()
        while len(transitions) < steps:
            if self.info is None or not self.info["action_available"]:
                self._start(summaries)
            encoded = self._encode()
            decision = self.policy.act(encoded)
            before_step = self.observation.decision_step
            candidate_count = len(self.observation.candidates)
            feasible_count = sum(self.observation.action_mask)
            target_masked_count = sum(c.status == "F1_TARGET_MASKED" for c in self.observation.candidates)
            budget_truncated = self.info["candidate_coverage"]["budget_truncated"]
            next_observation, reward, terminated, truncated, info = self.env.step(decision.action_index)
            self.observation, self.info = next_observation, info
            if info["selected_candidate_id"] is None:
                # 时间预算可能在策略计算期间耗尽，此次没有真实动作转移。
                summaries.append(self._summary())
                empty_steps += 1
                if empty_steps >= self.max_empty_episodes:
                    raise RuntimeError("连续策略计算超时，未收集到有效转移")
                continue
            if info["decision_step"] != before_step + 1:
                raise RuntimeError("环境提交步数与采样器不一致")
            empty_steps = 0
            self._episode_stats["objective_reward"] += float(info["reward_components"].objective_reward)
            self._episode_stats["failure_reward"] += float(info["reward_components"].failure_reward)
            self._episode_stats["f1_violation_reward"] += float(info["reward_components"].f1_violation_reward)
            self._episode_stats["candidate_total"] += candidate_count
            self._episode_stats["feasible_total"] += feasible_count
            self._episode_stats["target_masked_total"] += target_masked_count
            self._episode_stats["physical_feasible_total"] += feasible_count + target_masked_count
            self._episode_stats["truncated_budget_steps"] += int(budget_truncated)
            with torch.no_grad():
                next_value = float(self.policy.value(self._encode().to(self.policy.device))[0]) if info["bootstrap_allowed"] else 0.0
            transitions.append(Transition(
                snapshot_input(encoded), decision.action_index, decision.candidate_id,
                decision.log_prob, decision.value, float(reward), next_value,
                terminated, truncated, info["bootstrap_allowed"], self.episode_id,
                self.reward_configs[self.env.instance.config.instance_id].stage))
            if terminated or truncated:
                summaries.append(self._summary())
        return Rollout(tuple(transitions), policy_version, tuple(summaries))
