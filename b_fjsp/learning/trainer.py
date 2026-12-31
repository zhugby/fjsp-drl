"""组织实例采样、独立验收、基准保留、阶段切换及可恢复训练。"""
from copy import deepcopy
from dataclasses import dataclass
from time import monotonic

import torch

from ..candidates import CandidateConfig
from ..encoding import EncoderConfig, FeatureSchema, build_encoding_input, build_graph_template
from ..environment import BusinessSchedulingEnv, EpisodeConfig
from ..inference import InferenceConfig
from ..rewards import F1Baseline, RewardConfig, resolve_reward_config
from ..schedule_validator import validate_schedule
from .checkpoint import (instance_signature, load_checkpoint, save_checkpoint,
                         task_from_dict, task_to_dict)
from .policy import BusinessActorCritic, PolicyConfig
from .ppo import PPOConfig, PPOUpdater
from .rollout import RolloutCollector


@dataclass(frozen=True)
class ScheduleSolution:
    """通过独立验收的完整解；source 明确区分策略结果与保留基准。"""
    instance_id: str
    tasks: tuple
    report: object
    source: str
    preparation_seconds: float = 0.0

    @property
    def key(self):
        """完整可行解使用原始 F1、F2 字典序比较。"""
        values = self.report.recomputed_metrics
        return values["f1"], values["f2"]


def run_policy_episode(instance, policy, reward_config, candidate_config, episode_config,
                       *, deterministic=True, rule=False, inference_config=None):
    """运行一条轨迹并独立验收，规则回放用于构建和保留可行基准。"""
    started = monotonic()
    env = BusinessSchedulingEnv(instance, reward_config=reward_config,
                                 candidate_config=candidate_config, episode_config=episode_config,
                                 inference_config=inference_config)
    observation, info = env.reset(seed=0)
    template = build_graph_template(instance, policy.schema)
    while info["action_available"]:
        if rule:
            choices = [(i, c) for i, c in enumerate(observation.candidates) if observation.action_mask[i]]
            index = min(choices, key=lambda pair: (
                max(t.release_min for t in pair[1].tasks), pair[1].candidate_id))[0]
        else:
            inputs = build_encoding_input(instance, observation, template, policy.schema)
            index = policy.act(inputs, deterministic=deterministic).action_index
        observation, _, _, _, info = env.step(index)
    report = env.validate_current_schedule()
    if info["episode_status"] != "COMPLETED" or not report.valid:
        return None, info["episode_status"]
    source = "rule_baseline" if rule else "policy_greedy" if deterministic else "policy_sample"
    return ScheduleSolution(instance.config.instance_id, env.get_schedule(), report, source,
                            monotonic() - started), "COMPLETED"


class BusinessPPOTrainer:
    """单阶段训练会话；验证集只用于选模型，词表仅由训练实例建立。"""
    def __init__(self, training_instances, *, validation_instances=None, stage="stage1",
                 schema=None, encoder_config=None, policy_config=None, ppo_config=None,
                 candidate_config=None, episode_config=None, baseline_solutions=None,
                 f2_scale=10000, failure_penalty=1, evaluation_attempts=4, updater=None,
                 reward_configs=None, stage2_mode="hard_limit", f1_violation_penalty=1,
                 inference_config=None):
        """显式验证集须与训练集 ID 分离；demo 可省略验证集做功能检查。"""
        self.training_instances = tuple(training_instances)
        self.validation_is_training = validation_instances is None
        self.validation_instances = tuple(validation_instances) if validation_instances is not None else self.training_instances
        train_ids = [i.config.instance_id for i in self.training_instances]
        val_ids = [i.config.instance_id for i in self.validation_instances]
        if (not train_ids or not val_ids or len(set(train_ids)) != len(train_ids)
                or len(set(val_ids)) != len(val_ids)):
            raise ValueError("实例集合不能为空且内部 ID 须唯一")
        if not self.validation_is_training and set(train_ids) & set(val_ids):
            raise ValueError("显式训练集和验证集须使用不同实例 ID")
        if stage not in ("stage1", "stage2") or type(evaluation_attempts) is not int or evaluation_attempts <= 0:
            raise ValueError("阶段或推理尝试次数无效")
        self.instances = {i.config.instance_id: i for i in self.training_instances + self.validation_instances}
        self.stage = stage
        self.candidate_config = candidate_config or CandidateConfig()
        self.episode_config = episode_config or EpisodeConfig()
        self.evaluation_attempts = evaluation_attempts
        self.inference_config = inference_config if inference_config is not None else InferenceConfig()
        if not isinstance(self.inference_config, InferenceConfig):
            raise TypeError("inference_config 类型无效")
        self.schema = updater.policy.schema if updater else schema or FeatureSchema.fit(self.training_instances)
        self.updater = updater or PPOUpdater(
            BusinessActorCritic(self.schema, encoder_config or EncoderConfig(), policy_config or PolicyConfig()),
            ppo_config or PPOConfig(), stage=stage)
        if self.updater.stage != stage:
            raise ValueError("PPO 更新器阶段与会话阶段不一致")
        self.policy = self.updater.policy
        self.history = []
        self.best_state = None
        if baseline_solutions is None:
            if stage == "stage2":
                raise ValueError("阶段二须提供固定完整可行基准")
            baseline_solutions = {}
            for key, instance in self.instances.items():
                solution, status = run_policy_episode(instance, self.policy, RewardConfig(),
                                                       self.candidate_config, EpisodeConfig(), rule=True)
                if solution is None:
                    raise ValueError(f"规则基准生成失败 {key} {status}")
                baseline_solutions[key] = solution
        self.baselines = {}
        for key, instance in self.instances.items():
            original = baseline_solutions[key]
            report = validate_schedule(instance, original.tasks)
            if not report.valid or not report.complete:
                raise ValueError(f"基准独立验收失败 {key}")
            self.baselines[key] = ScheduleSolution(key, original.tasks, report, original.source,
                                                   original.preparation_seconds)
        self.reward_configs = {}
        for key, instance in self.instances.items():
            baseline = None
            if stage == "stage2":
                baseline = F1Baseline(key, instance.config.rule_version, instance.config.objective,
                                      self.baselines[key].key[0])
            config = RewardConfig(stage=stage, baseline=baseline, f2_scale=f2_scale,
                                  failure_penalty=failure_penalty, stage2_mode=stage2_mode,
                                  f1_violation_penalty=f1_violation_penalty) if reward_configs is None else reward_configs[key]
            if config.stage != stage:
                raise ValueError("恢复的奖励配置与会话阶段不一致")
            # 借助环境构造器核对基准实例、规则及目标参数，尚不开始回合。
            BusinessSchedulingEnv(instance, reward_config=config)
            if stage == "stage2" and config.baseline.f1_limit != self.baselines[key].key[0]:
                raise ValueError("阶段二基准上限与保留完整方案不一致")
            self.reward_configs[key] = resolve_reward_config(instance, config)
        self.collector = self._make_collector()

    def _make_collector(self, cursor=0, episode_id=0):
        """重新采样始终从新回合开始，不恢复旧策略轨迹。"""
        return RolloutCollector(self.policy, self.training_instances, self.reward_configs,
                                self.candidate_config, self.episode_config, cursor=cursor, episode_id=episode_id)

    def evaluate(self, instances=None):
        """固定验证随机序列，并隔离评估对训练采样 RNG 的影响。"""
        # manual_seed 会设置所有 CUDA 随机流，因此一并保存和恢复。
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(0)
            return self._evaluate(instances)

    def _evaluate(self, instances=None):
        """策略尝试与基准逐实例比较，失败率和最终解来源分别报告。"""
        selected = {}
        policy_results = {}
        policy_failures = 0
        attempts_failed = 0
        self.policy.eval()
        instances = tuple(instances) if instances is not None else self.validation_instances
        for instance in instances:
            key = instance.config.instance_id
            valid = []
            search_started = monotonic()
            for attempt in range(self.evaluation_attempts):
                solution, status = run_policy_episode(
                    instance, self.policy, self.reward_configs[key], self.candidate_config,
                    self.episode_config, deterministic=attempt == 0, inference_config=self.inference_config)
                if solution is None:
                    attempts_failed += 1
                else:
                    valid.append(solution)
            if not valid:
                policy_failures += 1
            policy_results[key] = min(valid, key=lambda solution: solution.key) if valid else None
            stored = self.baselines[key]
            report = validate_schedule(instance, stored.tasks)
            if not report.valid:
                raise ValueError(f"保留基准无法通过当前独立验收 {key}")
            incumbent = ScheduleSolution(key, stored.tasks, report, stored.source, stored.preparation_seconds)
            winner = min([incumbent, *valid], key=lambda solution: solution.key)
            # 相同目标时优先标明本次策略确实生成的可行解。
            matching = [s for s in valid if s.key == winner.key]
            if matching:
                winner = matching[0]
            elif winner is incumbent:
                winner = ScheduleSolution(key, incumbent.tasks, incumbent.report, "retained_baseline")
            selected[key] = ScheduleSolution(key, winner.tasks, winner.report, winner.source,
                                              stored.preparation_seconds + monotonic() - search_started)
        # 模型选择比较策略本身的结果，避免较强基准掩盖策略之间的差异。
        scored = [policy_results[key] or selected[key] for key in selected]
        score = (policy_failures, sum(float(s.key[0]) for s in scored),
                 sum(float(s.key[1]) for s in scored))
        return dict(solutions=selected, policy_solutions=policy_results,
                    score=score, policy_failures=policy_failures,
                    attempts_failed=attempts_failed,
                    retained_count=sum(s.source == "retained_baseline" for s in selected.values()))

    def train(self, updates, rollout_steps=256, *, evaluation_interval=1, on_update=None):
        """按间隔及最后一次更新评估，回调获取真实轨迹，最佳快照保留一致优化器。"""
        if type(updates) is not int or updates <= 0:
            raise ValueError("更新次数须为正整数")
        if type(evaluation_interval) is not int or evaluation_interval <= 0:
            raise ValueError("评估间隔须为正整数")
        logs = []
        for index in range(updates):
            started = monotonic()
            rollout = self.collector.collect(rollout_steps, policy_version=self.updater.update_count)
            sampled = monotonic()
            log = self.updater.update(rollout)
            updated = monotonic()
            should_evaluate = self.updater.update_count % evaluation_interval == 0 or index == updates - 1
            evaluation = self.evaluate() if should_evaluate else None
            log.update(stage=self.stage, validation_score=list(evaluation["score"]) if evaluation else None,
                       retained_count=evaluation["retained_count"] if evaluation else None,
                       policy_failures=evaluation["policy_failures"] if evaluation else None,
                       sampling_seconds=sampled - started, optimization_seconds=updated - sampled,
                       evaluation_seconds=monotonic() - updated, update_seconds=monotonic() - started,
                       completed_episodes=sum(e["status"] == "COMPLETED" for e in rollout.episodes),
                       failed_episodes=sum(e["status"] != "COMPLETED" for e in rollout.episodes))
            self.history.append(log)
            logs.append(log)
            if evaluation is not None and (self.best_state is None or evaluation["score"] < tuple(self.best_state["score"])):
                self.best_state = dict(model=deepcopy(self.policy.state_dict()),
                                       optimizer=deepcopy(self.updater.optimizer.state_dict()),
                                       update_count=self.updater.update_count, sample_count=self.updater.sample_count,
                                       score=list(evaluation["score"]))
            # 回调接收本次真实 rollout，日志可持续写出并保留原始回合边界。
            if on_update is not None:
                on_update(self, log, rollout, evaluation)
        return logs

    def select_best(self):
        """恢复验证选中的完整训练状态，同时丢弃尚未结束的采样回合。"""
        if self.best_state is None:
            raise ValueError("尚无可选模型，请先训练")
        self.policy.load_state_dict(self.best_state["model"])
        self.updater.optimizer.load_state_dict(self.best_state["optimizer"])
        self.updater.update_count = self.best_state["update_count"]
        self.updater.sample_count = self.best_state["sample_count"]
        self.collector.restart()

    def to_stage2(self, *, stage2_mode=None, f1_violation_penalty=None):
        """冻结第一层基准，继承表示和 Actor，Critic 与 Adam 从新状态开始。"""
        if self.stage != "stage1":
            raise ValueError("只有阶段一会话可以切换到阶段二")
        self.select_best()
        bank = self.evaluate(self.instances.values())["solutions"]
        policy = BusinessActorCritic(self.schema, self.policy.encoder_config, self.policy.policy_config).to(self.policy.device)
        inherited = {key: value for key, value in self.policy.state_dict().items() if not key.startswith("critic.")}
        policy.load_state_dict(inherited, strict=False)
        updater = PPOUpdater(policy, self.updater.config, stage="stage2")
        sample_reward = next(iter(self.reward_configs.values()))
        return BusinessPPOTrainer(
            self.training_instances, validation_instances=None if self.validation_is_training else self.validation_instances,
            stage="stage2", updater=updater, candidate_config=self.candidate_config,
            episode_config=self.episode_config, baseline_solutions=bank,
            f2_scale=sample_reward.f2_scale, failure_penalty=sample_reward.failure_penalty,
            stage2_mode=sample_reward.stage2_mode if stage2_mode is None else stage2_mode,
            f1_violation_penalty=(sample_reward.f1_violation_penalty if f1_violation_penalty is None
                                 else f1_violation_penalty),
            evaluation_attempts=self.evaluation_attempts, inference_config=self.inference_config)

    def save(self, path):
        """保存当前训练状态、固定基准和采样位置，恢复时明确从新回合开始。"""
        baselines = {key: dict(source=s.source, preparation_seconds=s.preparation_seconds,
                               tasks=[task_to_dict(t) for t in s.tasks])
                     for key, s in self.baselines.items()}
        metadata = dict(stage=self.stage, training_ids=[i.config.instance_id for i in self.training_instances],
                        validation_ids=[i.config.instance_id for i in self.validation_instances],
                        validation_is_training=self.validation_is_training, history=self.history,
                        evaluation_attempts=self.evaluation_attempts, resume_starts_new_episode=True,
                        instance_signatures={key: instance_signature(instance) for key, instance in self.instances.items()})
        save_checkpoint(path, self.updater, reward_configs=self.reward_configs,
                        candidate_config=self.candidate_config, episode_config=self.episode_config,
                        inference_config=self.inference_config,
                        metadata=metadata, baselines=baselines,
                        sampler=dict(cursor=self.collector.cursor, episode_id=self.collector.episode_id),
                        best_state=self.best_state)

    @classmethod
    def from_checkpoint(cls, path, training_instances, *, validation_instances=None, device="cpu"):
        """恢复参数、Adam、词表、基准和随机状态，重验输入及保存的基准任务。"""
        loaded = load_checkpoint(path, device=device)
        training_instances = tuple(training_instances)
        validation_instances = tuple(validation_instances) if validation_instances is not None else None
        validation = validation_instances if validation_instances is not None else training_instances
        if ([i.config.instance_id for i in training_instances] != loaded.metadata["training_ids"] or
                [i.config.instance_id for i in validation] != loaded.metadata["validation_ids"] or
                (validation_instances is None) != loaded.metadata["validation_is_training"]):
            raise ValueError("恢复的数据划分与 checkpoint 不一致")
        instances = {i.config.instance_id: i for i in training_instances + validation}
        if {key: instance_signature(instance) for key, instance in instances.items()} != loaded.metadata["instance_signatures"]:
            raise ValueError("当前业务输入与 checkpoint 保存内容不一致")
        baselines = {}
        for key, data in loaded.baselines.items():
            tasks = tuple(task_from_dict(t) for t in data["tasks"])
            report = validate_schedule(instances[key], tasks)
            if not report.valid:
                raise ValueError(f"保存基准与当前实例不一致 {key}")
            baselines[key] = ScheduleSolution(key, tasks, report, data["source"], data.get("preparation_seconds", 0.0))
        trainer = cls(training_instances, validation_instances=validation_instances,
                      stage=loaded.metadata["stage"], updater=loaded.updater,
                      reward_configs=loaded.reward_configs, baseline_solutions=baselines,
                      candidate_config=loaded.candidate_config, episode_config=loaded.episode_config,
                      evaluation_attempts=loaded.metadata["evaluation_attempts"],
                      inference_config=loaded.inference_config)
        trainer.history = loaded.metadata["history"]
        trainer.best_state = loaded.best_state
        trainer.collector = trainer._make_collector(**loaded.sampler)
        return trainer
