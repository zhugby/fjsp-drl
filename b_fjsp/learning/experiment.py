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
from typing import Optional

import torch

from ..encoding import EncoderConfig
from ..inference import InferenceConfig
from ..batch_operators import CandidateDiagnostics
from .baselines import (FINAL_SELECTION_PROTOCOL, RULE_METHODS, benchmark_trials,
                        compare_results, select_final_schedule, summarize_trials)
from .checkpoint import (BUSINESS_SEMANTICS, CANDIDATE_PROTOCOL, instance_signature,
                         reward_to_dict, task_to_dict)
from .ppo import PPOConfig
from .run_logging import RunLogger, plain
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
    # 新实验按新版方案训练；设为 hard_limit 可做旧奖励口径的对照实验。
    stage2_mode: str = "soft_terminal"
    f1_violation_penalty: float = 1.0
    # 推理保护与训练奖励独立；None 用于复现旧配置的执行行为。
    inference_f1_target_mask: Optional[bool] = True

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
        if self.stage2_mode not in ("hard_limit", "soft_terminal"):
            raise ValueError("阶段二模式无效")
        from ..rewards import RewardConfig
        RewardConfig(stage2_mode=self.stage2_mode, f1_violation_penalty=self.f1_violation_penalty)
        InferenceConfig(self.inference_f1_target_mask)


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
        self.inference_config = InferenceConfig(config.inference_f1_target_mask)

    def context(self, instance_id, update, samples):
        """每行记录完整对齐坐标，两个阶段的采样横轴分别计数。"""
        reference = self.references.get(instance_id, {})
        return dict(seed=self.seed, evaluation_seed=self.config.evaluation_seed,
                    stage=self.trainer.stage, update=update, samples=samples, instance_id=instance_id,
                    reference_f1=reference.get("f1"), reference_f2=reference.get("f2"))

    def trials(self, instance, method, policy, attempts, context, captures=None):
        """写出每一条原始评估轨迹，失败原因不会被最佳轨迹汇总掩盖。"""
        schedules = []
        rows = benchmark_trials(instance, self.trainer.reward_configs[instance.config.instance_id],
                                self.trainer.candidate_config, self.trainer.episode_config,
                                method, attempts=attempts, seed=self.config.evaluation_seed, policy=policy,
                                inference_config=self.inference_config,
                                on_schedule=(lambda tasks, report: schedules.append(tasks)) if captures is not None else None)
        if captures is not None:
            captures.extend(zip(rows, schedules))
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
                                         seed=self.config.evaluation_seed, inference_config=self.inference_config)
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

    def combined(self, instance, policy_row, trajectories, context):
        """统一选优并保存本轮精确任务，甘特图直接使用该交付而不另选一遍。"""
        key = instance.config.instance_id
        baseline = self.trainer.baselines[key]
        config = self.trainer.reward_configs[key]
        selection = select_final_schedule(instance, baseline, trajectories, config)
        winner = selection.winner
        values = winner.report.recomputed_metrics
        spent = sum(row["elapsed_seconds"] for row, _ in trajectories)
        result = dict(policy_row)
        diagnostics = CandidateDiagnostics()
        for row, _ in trajectories:
            diagnostics.merge(row.get("candidate_diagnostics", {}))
        result.update(method="final_combined", budget_class="composite", complete=True,
                      quantity_complete=True, independent_valid=True, episode_status="COMPLETED",
                      **winner.provenance(), f1=values["f1"], f2=values["f2"],
                      wash_count=values["wash_count"], change_count=values["change_count"],
                      change_and_wash_min=values["change_and_wash_min"],
                      max_wash_interval_min=values["max_wash_interval_min"],
                      within_limit=True if config.baseline else None, remaining_qty_kg={},
                      trials=selection.trajectory_count, valid_trials=selection.valid_trajectories,
                      trajectory_budget=selection.trajectory_count,
                      trajectory_success_rate=selection.valid_trajectories/selection.trajectory_count,
                      candidate_total=sum(r["candidate_total"] for r, _ in trajectories),
                      feasible_total=sum(r["feasible_total"] for r, _ in trajectories),
                      target_masked_total=sum(r.get("target_masked_total", 0) for r, _ in trajectories),
                      physical_feasible_total=sum(r.get("physical_feasible_total", 0) for r, _ in trajectories),
                      cumulative_reward=None, objective_reward=None, failure_reward=None, f1_violation_reward=None,
                      candidate_diagnostics=diagnostics.snapshot(),
                      partial_f1=None, f2_contribution=None, decision_steps=None,
                      postprocess_attempts=selection.postprocess_attempts,
                      postprocess_valid=len(selection.postprocessed),
                      postprocess_seconds=selection.postprocess_seconds,
                      selection_candidates=sum(r["accepted"] for r in selection.audit),
                      selection_seconds=selection.selection_seconds,
                      baseline_preparation_seconds=baseline.preparation_seconds,
                      elapsed_seconds=spent+baseline.preparation_seconds+selection.selection_seconds)
        self.logger.append_json("selection_audit.jsonl", dict(
            **context, **winner.provenance(), candidates=selection.audit,
            postprocess_attempts=selection.postprocess_attempts, trajectory_budget=selection.trajectory_count))
        directory = self.logger.directory / "final_schedules" / self.trainer.stage
        directory.mkdir(parents=True, exist_ok=True)
        if key in (".", "..") or "/" in key or "\\" in key:
            raise ValueError("实例 ID 不能作为排程文件名")
        saved = dict(instance_id=key, stage=self.trainer.stage, update=context["update"],
                     training_stage2_mode=config.stage2_mode, inference_config=asdict(self.inference_config),
                     **winner.provenance(), metrics=values, baseline_origin=baseline.source,
                     trial_count=selection.trajectory_count, valid_trials=selection.valid_trajectories,
                     postprocess_attempts=selection.postprocess_attempts,
                     postprocess_valid=len(selection.postprocessed),
                     tasks=[task_to_dict(task) for task in winner.tasks])
        (directory / f"{key}.json").write_text(json.dumps(plain(saved), ensure_ascii=False, indent=2), encoding="utf-8")
        # 单列最佳烧结重排；其输入已消耗贪心加 K 次采样预算，不计为新的模型轨迹。
        post = dict(result, method="ready_sinter", budget_class="postprocess",
                    trajectory_budget=0, trials=0, valid_trials=0, trajectory_success_rate=None,
                    input_trajectory_budget=selection.trajectory_count)
        if selection.postprocessed:
            best = min(selection.postprocessed, key=lambda c: (*c.key, c.candidate_id))
            post.update(best.provenance())
            for name in ("f1", "f2", "wash_count", "change_count", "change_and_wash_min", "max_wash_interval_min"):
                post[name] = best.report.recomputed_metrics[name]
        else:
            post.update(complete=False, quantity_complete=False, independent_valid=False,
                        episode_status="POSTPROCESS_NO_SOLUTION", source="ready_sinter", parent_source=None,
                        f1=None, f2=None, within_limit=None, selected_candidate_id=None,
                        selected_trial=None, selected_trial_seed=None)
        return result, post

    def evaluate(self, update, samples):
        """逐实例写出单轨迹、多轨迹和组合结果，比较字段不混用推理预算。"""
        all_rows = []
        for instance in self.trainer.validation_instances:
            key = instance.config.instance_id
            context = self.context(key, update, samples)
            fixed = self.fixed_baselines(instance, context)
            trajectories = []
            greedy = self.trials(instance, "ppo_greedy", self.trainer.policy, 1, context, trajectories)
            sampled = self.trials(instance, "ppo_sample", self.trainer.policy,
                                   self.config.search_attempts, context, trajectories)
            combined, postprocessed = self.combined(instance, sampled, trajectories, context)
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
            rows = [*fixed.values(), greedy, sampled, historical, postprocessed, combined]
            for row in rows:
                initial = fixed["initial_sample"] if row["budget_class"] in ("multi", "composite", "historical") else fixed["initial_greedy"]
                enriched = {**context, **row, "vs_initial": compare_results(row, initial),
                            "vs_rule": compare_results(row, reference_rule)}
                self.logger.append_evaluation("evaluations.csv", enriched)
                self.logger.append_evaluation("per_instance_results.csv", enriched)
                all_rows.append(enriched)
        return all_rows


def run_experiment(instances, output_dir, config=None, *, encoder_config=None, ppo_config=None,
                   reference_metrics=None, candidate_config=None):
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
                        business_semantics=BUSINESS_SEMANTICS, candidate_protocol=CANDIDATE_PROTOCOL,
                        ppo=asdict(ppo_config), code=code_revision(), python=platform.python_version(),
                        torch=str(torch.__version__), device="cpu", validation_is_training=True,
                        input_signatures={i.config.instance_id: instance_signature(i) for i in instances},
                        internal_validation_seed=0,
                        internal_selection_protocol="one greedy plus K-1 sampled trajectories",
                        final_selection_protocol=FINAL_SELECTION_PROTOCOL,
                        evaluation_protocol="single vs single; K sampled vs K sampled; composite uses 1 greedy + K samples + retained + sintering")
        logger = RunLogger(folder, manifest)
        started = monotonic()
        try:
            initialized = monotonic()
            trainer = BusinessPPOTrainer(instances, encoder_config=encoder_config, ppo_config=ppo_config,
                                         evaluation_attempts=config.search_attempts,
                                         candidate_config=candidate_config,
                                         inference_config=InferenceConfig(config.inference_f1_target_mask))
            for stage in ("stage1", "stage2"):
                logger.append_json("stage_config.jsonl", dict(
                    stage=stage, setup_seconds=monotonic() - initialized,
                    candidate_config=trainer.candidate_config, episode_config=trainer.episode_config,
                    inference_config=trainer.inference_config,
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
                training_started = monotonic()
                trainer.train(updates, config.rollout_steps, evaluation_interval=config.evaluation_interval,
                              on_update=on_update)
                # 每个阶段结束便打印，直接调用实验函数也能看到训练进度和耗时。
                stage_seconds = monotonic()-training_started
                print(f"种子 {seed} {stage} 训练更新耗时：{stage_seconds:.2f} 秒（{updates} 次更新，含评估）", flush=True)
                trainer.save(folder / f"{stage}_latest.pt")
                trainer.select_best()
                trainer.save(folder / f"{stage}.pt")
                if stage == "stage1":
                    initialized = monotonic()
                    trainer = trainer.to_stage2(stage2_mode=config.stage2_mode,
                                               f1_violation_penalty=config.f1_violation_penalty)
            logger.write_status("completed", elapsed_seconds=monotonic() - started)
        except Exception as error:
            logger.write_status("failed", error=str(error), elapsed_seconds=monotonic() - started)
            raise
        manifests.append(folder)
    return tuple(manifests)


def load_reference_metrics(instances, directory):
    """读取已有可行参考目标供展示，参考目标不参与奖励、基准上限或模型选择。"""
    root = Path(directory)
    if (root / "train").is_dir() and not (root / "instance.json").is_file():
        root = root / "train"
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
