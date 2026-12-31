"""单实例业务排程环境，封装候选、提交、奖励和独立验收。"""
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import math
from threading import RLock
from time import monotonic
from typing import Optional

from .candidate_generator import generate_candidates
from .batch_operators import CandidateDiagnostics
from .candidates import CandidateConfig
from .observations import build_observation
from .inference import InferenceConfig
from .rewards import (RewardConfig, RewardBreakdown, calculate_reward, objective_values,
                      resolve_reward_config)
from .schedule_validator import ScheduleIssue, validate_schedule
from .state import commit, create_initial_state

ZERO = Decimal(0)


class InvalidActionError(ValueError):
    """动作越界、类型错误或被掩码屏蔽时抛出，环境状态保持原值。"""


class EpisodeStateError(RuntimeError):
    """未 reset 或回合已经结束时拒绝继续提交动作。"""


@dataclass(frozen=True)
class EpisodeConfig:
    """步数限制按决策计数，时间限制按自然运行秒数在操作边界检查。"""
    max_steps: Optional[int] = None
    time_limit_seconds: Optional[float] = None

    def __post_init__(self):
        """允许零步或零秒用于显式截断，拒绝负数和非有限预算。"""
        if self.max_steps is not None and (type(self.max_steps) is not int or self.max_steps < 0):
            raise ValueError("max_steps 必须为非负整数或 None")
        if self.time_limit_seconds is not None:
            value = self.time_limit_seconds
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("time_limit_seconds 必须为非负有限秒数或 None")


class BusinessSchedulingEnv:
    """一步提交一个候选；内部状态私有，观察、任务和报告均安全导出。"""
    def __init__(self, instance, *, candidate_config=None, reward_config=None, episode_config=None,
                 inference_config=None):
        """绑定静态实例及回合配置，首次使用前须调用 reset。"""
        self.instance = instance
        self.candidate_config = candidate_config if candidate_config is not None else CandidateConfig()
        self.reward_config = reward_config if reward_config is not None else RewardConfig()
        self.episode_config = episode_config if episode_config is not None else EpisodeConfig()
        if not isinstance(self.candidate_config, CandidateConfig):
            raise TypeError("candidate_config 类型无效")
        if not isinstance(self.reward_config, RewardConfig):
            raise TypeError("reward_config 类型无效")
        self.reward_config = resolve_reward_config(instance, self.reward_config)
        # 训练采样器不传此项，使用继承配置；推理可覆盖保护但不改变训练奖励。
        self.inference_config = inference_config if inference_config is not None else InferenceConfig(None)
        if not isinstance(self.inference_config, InferenceConfig):
            raise TypeError("inference_config 类型无效")
        if not isinstance(self.episode_config, EpisodeConfig):
            raise TypeError("episode_config 类型无效")
        baseline = self.reward_config.baseline
        if baseline is not None and (baseline.instance_id != instance.config.instance_id or
                                     baseline.rule_version != instance.config.rule_version or
                                     baseline.objective != instance.config.objective):
            raise ValueError("阶段二基准与当前实例、规则或目标口径不匹配")
        self._lock = RLock()
        self._state = None
        self._status = "NOT_RESET"

    @property
    def action_mask(self):
        """返回当前候选的只读掩码，截断后仍可保留有效后继观察供 bootstrap。"""
        with self._lock:
            self._require_reset()
            return self._observation.action_mask

    def _require_reset(self):
        """拒绝在尚未创建回合时读取或提交动态状态。"""
        if self._state is None:
            raise EpisodeStateError("请先调用 reset")

    def _time_exceeded(self):
        """时间预算为边界检查，正在执行的确定性提交或候选生成不会被中断。"""
        limit = self.episode_config.time_limit_seconds
        return limit is not None and monotonic() - self._started_at >= limit

    def _update_status(self):
        """完整验收优先；未完成时检查目标、候选及步数、时间预算。"""
        data = self._state.snapshot()
        complete = not any(data["remaining"].values())
        if complete:
            self._report = validate_schedule(self.instance, data["tasks"])
            # 完整 F1/F2 与状态目标累计再次核对，防止奖励状态漂移。
            values = self._report.recomputed_metrics
            if self._report.valid and (abs(values["f1"] - self._values.f1) > Decimal("0.00000001") or
                                       abs(values["f2"] - self._values.f2_contribution) > Decimal("0.00000001")):
                self._report.valid = False
                self._report.issues.append(ScheduleIssue(
                    "OBJECTIVE_STATE_MISMATCH", "状态目标累计与独立重算不一致"))
            if not self._report.valid:
                self._status = "VALIDATION_FAILED"
                self._batch = None
                return
        if self.inference_config.limit_enforced(self.reward_config):
            cap = self.reward_config.baseline.f1_limit + self.reward_config.f1_tolerance
            if self._values.f1 > cap:
                self._status = "OBJECTIVE_LIMIT_EXCEEDED"
                self._batch = None
                return
        if complete:
            self._status = "COMPLETED"
            self._batch = None
            return
        self._batch = self._generate_batch()
        if not any(self._batch.mask):
            self._status = ("F1_TARGET_EXHAUSTED" if self._batch.status == "F1_TARGET_EXHAUSTED"
                            else "NO_CANDIDATE_FOUND")
        elif self._decision_step >= self._max_steps:
            self._status = "STEP_LIMIT"
        elif self._time_exceeded():
            self._status = "TIME_LIMIT"
        else:
            self._status = "RUNNING"

    def _generate_batch(self):
        """按奖励模式生成候选，普通扩展和独立保底预算分别记录。"""
        if self.inference_config.mask_enabled(self.reward_config):
            batch = generate_candidates(self.instance, self._state, self.candidate_config,
                                        reward_config=self.reward_config, values=self._values,
                                        f1_target_mask_override=True)
        else:
            batch = generate_candidates(self.instance, self._state, self.candidate_config)
        self._candidate_diagnostics.record_batch(batch)
        return batch

    def _refresh_observation(self):
        """把当前版本转换成冻结观察，候选计划留在环境内部。"""
        self._observation = build_observation(
            self.instance, self._state, self._batch, self._values,
            self._decision_step, self.reward_config, self._status)

    def _info(self, reward, selected=None, task_ids=()):
        """返回独立诊断副本，避免调用方修改回合内保存的验收报告。"""
        data = self._state.snapshot()
        active = self._status == "RUNNING"
        bootstrap = (active or self._status in ("STEP_LIMIT", "TIME_LIMIT")) and bool(self._batch and any(self._batch.mask))
        return dict(
            instance_id=self.instance.config.instance_id, state_version=self._state.version,
            decision_step=self._decision_step, episode_status=self._status, seed=self._seed,
            action_available=active and bool(self._batch and any(self._batch.mask)),
            selected_candidate_id=selected, committed_task_ids=task_ids,
            delta_f1=reward.delta_f1, delta_f2=reward.delta_f2, reward_components=reward,
            cumulative_reward=self._cumulative_reward, objectives=self._values,
            candidate_stats=self._batch.stats if self._batch else None,
            candidate_coverage=self._batch.coverage if self._batch else None,
            effective_failure_penalty=self.reward_config.failure_penalty,
            stage2_mode=self.reward_config.stage2_mode,
            inference_f1_target_mask=self.inference_config.f1_target_mask,
            effective_f1_target_mask=self.inference_config.mask_enabled(self.reward_config),
            effective_f1_limit_enforced=self.inference_config.limit_enforced(self.reward_config),
            candidate_timings=self._batch.timings if self._batch else None,
            candidate_diagnostics=self._candidate_diagnostics.snapshot(),
            remaining_qty_kg={op: units * self.instance.config.weight_step_kg
                              for op, units in data["remaining"].items() if units},
            bootstrap_allowed=bootstrap, terminated=self._status == "COMPLETED",
            truncated=self._status not in ("RUNNING", "COMPLETED"),
            validation_report=deepcopy(self._report),
            final_metrics=deepcopy(self._report.recomputed_metrics) if self._report else None)

    def reset(self, *, seed=None):
        """恢复输入初始状态；当前策略确定性，seed 只记录回合复现元数据。"""
        if seed is not None and type(seed) is not int:
            raise ValueError("seed 必须为整数或 None")
        with self._lock:
            self._state = create_initial_state(self.instance)
            self._seed = seed
            self._started_at = monotonic()
            self._decision_step = 0
            self._max_steps = self.episode_config.max_steps
            if self._max_steps is None:
                self._max_steps = sum(self._state.snapshot()["remaining"].values())
            self._report = None
            self._batch = None
            self._values = objective_values(self.instance, self._state.snapshot())
            self._cumulative_reward = ZERO
            self._candidate_diagnostics = CandidateDiagnostics()
            self._update_status()
            self._refresh_observation()
            empty = RewardBreakdown(ZERO, ZERO, ZERO, ZERO, ZERO)
            return self._observation, self._info(empty)

    def step(self, action_index):
        """提交当前候选下标；非法动作不改变状态、步数或累计奖励。"""
        with self._lock:
            self._require_reset()
            if self._status != "RUNNING":
                raise EpisodeStateError("当前回合已结束，请先调用 reset")
            if type(action_index) is not int or not 0 <= action_index < len(self._batch.candidates):
                raise InvalidActionError("动作下标必须为范围内的整数")
            if not self._batch.mask[action_index]:
                raise InvalidActionError("该动作被掩码屏蔽")
            # 用户思考或策略推理也消耗时间；超时时不再提交所选任务。
            if self._time_exceeded():
                self._status = "TIME_LIMIT"
                self._refresh_observation()
                empty = RewardBreakdown(ZERO, ZERO, ZERO, ZERO, ZERO)
                return self._observation, ZERO, False, True, self._info(empty)
            candidate = self._batch.candidates[action_index]
            before = self._values
            receipt = commit(self.instance, self._state, candidate.plan)
            self._candidate_diagnostics.record_selected(candidate)
            self._decision_step += 1
            self._values = objective_values(self.instance, self._state.snapshot())
            self._update_status()
            reward = calculate_reward(self.reward_config, before, self._values, self._status)
            self._cumulative_reward += reward.total
            self._refresh_observation()
            info = self._info(reward, candidate.candidate_id, receipt.task_ids)
            return self._observation, reward.total, info["terminated"], info["truncated"], info

    def step_candidate(self, candidate_id):
        """按当前稳定候选 ID 执行动作，复用下标接口的全部检查。"""
        with self._lock:
            self._require_reset()
            if self._status != "RUNNING":
                raise EpisodeStateError("当前回合已结束，请先调用 reset")
            for index, candidate in enumerate(self._batch.candidates):
                if candidate.candidate_id == candidate_id:
                    return self.step(index)
            raise InvalidActionError("候选 ID 不属于当前候选列表")

    def get_schedule(self):
        """返回冻结任务构成的元组快照，避免暴露内部任务列表。"""
        with self._lock:
            self._require_reset()
            return tuple(self._state.snapshot()["tasks"])

    def validate_current_schedule(self, *, require_complete=True):
        """按调用方要求独立检查当前任务，可用于完整或部分排程验收。"""
        with self._lock:
            self._require_reset()
            return validate_schedule(self.instance, self.get_schedule(), require_complete=require_complete)
