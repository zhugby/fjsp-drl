"""固定 7 个 demo 的日志与对照实验，默认只运行单种子少量更新。"""
from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import Decimal
import json
from pathlib import Path
import platform
import random
import subprocess
from time import monotonic

import torch

from ..encoding import EncoderConfig
from ..schedule_validator import validate_schedule
from .baselines import RULE_METHODS, benchmark_trials, compare_results, summarize_trials
from .checkpoint import instance_signature, reward_to_dict
from .ppo import PPOConfig
from .run_logging import RunLogger
from .trainer import BusinessPPOTrainer


@dataclass(frozen=True)
class ExperimentConfig:
    """默认每阶段两次更新；种子列表和长度均须由用户显式扩大。"""
    seeds: tuple = (0,)
    stage1_updates: int = 2
    stage2_updates: int = 2
    rollout_steps: int = 128
    evaluation_interval: int = 1
    search_attempts: int = 4
    evaluation_seed: int = 2026

    def __post_init__(self):
        """拒绝重复种子、布尔参数和无效预算。"""
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(type(s) is not int for s in self.seeds):
            raise ValueError("种子须为非空且不重复的整数序列")
        object.__setattr__(self, "seeds", tuple(self.seeds))
        for value in (self.stage1_updates, self.stage2_updates, self.rollout_steps,
                      self.evaluation_interval, self.search_attempts):
            if type(value) is not int or value <= 0:
                raise ValueError("实验长度及预算须为正整数")
        if type(self.evaluation_seed) is not int:
            raise ValueError("评估种子须为整数")


def code_revision():
    """读取代码版本和未提交状态，仓库信息不可用时明确留空。"""
    root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                  text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                    text=True, check=True).stdout.strip())
        return dict(commit=revision, dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, dirty=None)


class ExperimentEvaluation:
    """缓存同阶段的固定对照，逐 checkpoint 评估当前策略自身和组合结果。"""
    def __init__(self, trainer, logger, config, seed, reference_metrics=None):
        """阶段二单独捕获刚切换的初始策略及固定 F1 上限。"""
        self.trainer, self.logger, self.config, self.seed = trainer, logger, config, seed
        self.initial_policy = deepcopy(trainer.policy).eval()
        self.cache = {}
        self.best_policy = {}
        self.references = reference_metrics or {}

    def context(self, instance_id, update, samples):
        """每行记录完整对齐坐标，两个阶段的采样横轴分别计数。"""
        reference = self.references.get(instance_id, {})
        return dict(seed=self.seed, evaluation_seed=self.config.evaluation_seed,
                    stage=self.trainer.stage, update=update, samples=samples, instance_id=instance_id,
                    reference_f1=reference.get("f1"), reference_f2=reference.get("f2"))

    def trials(self, instance, method, policy, attempts, context):
        """写出每一条原始评估轨迹，失败原因不会被最佳轨迹汇总掩盖。"""
        rows = benchmark_trials(instance, self.trainer.reward_configs[instance.config.instance_id],
                                self.trainer.candidate_config, self.trainer.episode_config,
                                method, attempts=attempts, seed=self.config.evaluation_seed, policy=policy)
        for row in rows:
            self.logger.append_evaluation("evaluation_trials.csv", {
                **context, **row, "budget_class": "single" if attempts == 1 else "multi"})
        return summarize_trials(rows)

    def fixed_baselines(self, instance, context):
        """每阶段构建一次规则、随机及初始模型对照，之后复制指标并标记缓存。"""
        key = instance.config.instance_id
        if key in self.cache:
            return {name: dict(row, cached=True) for name, row in self.cache[key].items()}
        rows = {}
        for method in RULE_METHODS:
            rows[method] = self.trials(instance, method, None, 1, context)
        random_trials = benchmark_trials(instance, self.trainer.reward_configs[key],
                                         self.trainer.candidate_config, self.trainer.episode_config,
                                         "random", attempts=self.config.search_attempts,
                                         seed=self.config.evaluation_seed)
        for row in random_trials:
            self.logger.append_evaluation("evaluation_trials.csv", {**context, **row, "budget_class": "multi"})
        rows["random_single"] = summarize_trials(random_trials[:1], method="random_single")
        rows["random_sample"] = summarize_trials(random_trials, method="random_sample")
        rows["initial_greedy"] = self.trials(instance, "initial_greedy", self.initial_policy, 1, context)
        rows["initial_sample"] = self.trials(instance, "initial_sample", self.initial_policy,
                                            self.config.search_attempts, context)
        for row in rows.values():
            self.logger.append_evaluation("baseline_results.csv", {**context, **row})
        self.cache[key] = deepcopy(rows)
        return rows

    def combined(self, instance, policy_row):
        """与已验收基准字典序选优，组合时间包含基准准备及全部策略尝试。"""
        started = monotonic()
        baseline = self.trainer.baselines[instance.config.instance_id]
        report = validate_schedule(instance, baseline.tasks)
        if not report.valid:
            raise ValueError("实验基准独立验收失败")
        values = report.recomputed_metrics
        result = dict(policy_row)
        if not policy_row["complete"] or (values["f1"], values["f2"]) < (policy_row["f1"], policy_row["f2"]):
            cap = self.trainer.reward_configs[instance.config.instance_id].baseline
            result.update(complete=True, quantity_complete=True, independent_valid=True,
                          episode_status="COMPLETED", source="retained_baseline",
                          f1=values["f1"], f2=values["f2"], wash_count=values["wash_count"],
                          change_count=values["change_count"], change_and_wash_min=values["change_and_wash_min"],
                          max_wash_interval_min=values["max_wash_interval_min"],
                          remaining_qty_kg={}, within_limit=(values["f1"] <= cap.f1_limit) if cap else None,
                          cumulative_reward=None, objective_reward=None, failure_reward=None,
                          decision_steps=None)
        result.update(method="final_combined", budget_class="composite",
                      baseline_preparation_seconds=baseline.preparation_seconds,
                      elapsed_seconds=policy_row["elapsed_seconds"] + baseline.preparation_seconds + monotonic() - started)
        return result

    def evaluate(self, update, samples):
        """逐实例写出单轨迹、多轨迹和组合结果，比较字段不混用推理预算。"""
        all_rows = []
        for instance in self.trainer.validation_instances:
            key = instance.config.instance_id
            context = self.context(key, update, samples)
            fixed = self.fixed_baselines(instance, context)
            greedy = self.trials(instance, "ppo_greedy", self.trainer.policy, 1, context)
            sampled = self.trials(instance, "ppo_sample", self.trainer.policy,
                                   self.config.search_attempts, context)
            combined = self.combined(instance, sampled)
            old = self.best_policy.get(key)
            historical = dict(sampled) if old is None or compare_results(sampled, old) == "win" else dict(old)
            historical.update(
                method="ppo_best_so_far", budget_class="historical", source="historical_policy",
                elapsed_seconds=sampled["elapsed_seconds"] + (old["elapsed_seconds"] if old else 0),
                trajectory_budget=sampled["trajectory_budget"] + (old["trajectory_budget"] if old else 0),
                trials=sampled["trials"] + (old["trials"] if old else 0),
                valid_trials=sampled["valid_trials"] + (old["valid_trials"] if old else 0),
                candidate_total=sampled["candidate_total"] + (old["candidate_total"] if old else 0),
                feasible_total=sampled["feasible_total"] + (old["feasible_total"] if old else 0))
            historical["trajectory_success_rate"] = historical["valid_trials"] / historical["trials"]
            self.best_policy[key] = historical
            # 固定采用现有最早释放规则作为成对参照，其他规则单独保留完整结果。
            reference_rule = fixed["earliest_release"]
            rows = [*fixed.values(), greedy, sampled, historical, combined]
            for row in rows:
                initial = fixed["initial_sample"] if row["budget_class"] in ("multi", "composite", "historical") else fixed["initial_greedy"]
                enriched = {**context, **row, "vs_initial": compare_results(row, initial),
                            "vs_rule": compare_results(row, reference_rule)}
                self.logger.append_evaluation("evaluations.csv", enriched)
                self.logger.append_evaluation("per_instance_results.csv", enriched)
                all_rows.append(enriched)
        return all_rows


def run_experiment(instances, output_dir, config=None, *, encoder_config=None, ppo_config=None,
                   reference_metrics=None):
    """执行用户配置的短实验，持续记录日志并保存各阶段模型。"""
    config = config or ExperimentConfig()
    encoder_config = encoder_config or EncoderConfig(hidden_dim=32, category_dim=4)
    ppo_config = ppo_config or PPOConfig(epochs=1, minibatch_size=32)
    instances = tuple(instances)
    if not instances:
        raise ValueError("实例不能为空")
    root = Path(output_dir)
    manifests = []
    if any((root / f"seed_{seed}" / "run_config.json").exists() for seed in config.seeds):
        raise FileExistsError("运行目录已存在，请使用新的实验目录")
    for seed in config.seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        folder = root / f"seed_{seed}"
        manifest = dict(experiment=asdict(config), seed=seed, encoder=asdict(encoder_config),
                        ppo=asdict(ppo_config), code=code_revision(), python=platform.python_version(),
                        torch=str(torch.__version__), device="cpu", validation_is_training=True,
                        input_signatures={i.config.instance_id: instance_signature(i) for i in instances},
                        internal_validation_seed=0,
                        internal_selection_protocol="one greedy plus K-1 sampled trajectories",
                        evaluation_protocol="single vs single; K sampled vs K sampled; composite separately")
        logger = RunLogger(folder, manifest)
        started = monotonic()
        try:
            initialized = monotonic()
            trainer = BusinessPPOTrainer(instances, encoder_config=encoder_config, ppo_config=ppo_config,
                                         evaluation_attempts=config.search_attempts)
            for stage in ("stage1", "stage2"):
                logger.append_json("stage_config.jsonl", dict(
                    stage=stage, setup_seconds=monotonic() - initialized,
                    candidate_config=trainer.candidate_config, episode_config=trainer.episode_config,
                    reward_configs={k: reward_to_dict(v) for k, v in trainer.reward_configs.items()},
                    baseline_preparation_seconds={k: b.preparation_seconds for k, b in trainer.baselines.items()}))
                evaluation = ExperimentEvaluation(trainer, logger, config, seed, reference_metrics)
                trainer.save(folder / f"{stage}_initial.pt")
                evaluation.evaluate(0, 0)
                def on_update(current, log, rollout, internal_evaluation):
                    """落盘真实采样和更新，按配置频率单独运行公平预算对照。"""
                    logger.append_json("updates.jsonl", dict(seed=seed, **log))
                    for episode in rollout.episodes:
                        logger.append_json("episodes.jsonl", dict(
                            seed=seed, logged_at_update=log["update"], logged_at_samples=log["samples"], **episode))
                    if internal_evaluation is not None:
                        tick_started = monotonic()
                        rows = evaluation.evaluate(log["update"], log["samples"])
                        logger.append_json("evaluation_timing.jsonl", dict(
                            stage=current.stage, update=log["update"], elapsed_seconds=monotonic()-tick_started,
                            result_rows=len(rows)))
                updates = config.stage1_updates if stage == "stage1" else config.stage2_updates
                trainer.train(updates, config.rollout_steps, evaluation_interval=config.evaluation_interval,
                              on_update=on_update)
                trainer.save(folder / f"{stage}_latest.pt")
                trainer.select_best()
                trainer.save(folder / f"{stage}.pt")
                if stage == "stage1":
                    initialized = monotonic()
                    trainer = trainer.to_stage2()
            logger.write_status("completed", elapsed_seconds=monotonic() - started)
        except Exception as error:
            logger.write_status("failed", error=str(error), elapsed_seconds=monotonic() - started)
            raise
        manifests.append(folder)
    return tuple(manifests)


def load_reference_metrics(instances, directory):
    """读取已有可行参考目标供展示，参考目标不参与奖励、基准上限或模型选择。"""
    root = Path(directory)
    results = {}
    for instance in instances:
        path = root / instance.config.instance_id / "expected.json"
        if not path.exists():
            path = root / "expected.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        if data["instance_id"] != instance.config.instance_id:
            continue
        metrics = [s["metrics"] for s in data["scenarios"] if s["reference"]["complete"]]
        if metrics:
            results[instance.config.instance_id] = min(metrics, key=lambda m: (m["f1"], m["f2"]))
    return results
