"""训练日志、规则对照、曲线及短实验的正确性测试。"""
from decimal import Decimal
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import torch

from b_fjsp import BusinessSchedulingEnv, CandidateConfig, EpisodeConfig, RewardConfig, load_instance
from b_fjsp.encoding import EncoderConfig, FeatureSchema
from b_fjsp.learning.baselines import (RULE_METHODS, benchmark_trials, choose_rule,
                                      compare_results, evaluation_seed, summarize_trials)
from b_fjsp.learning.curves import generate_curves, metric_series, read_csv, read_jsonl
from b_fjsp.learning.experiment import ExperimentConfig, load_reference_metrics, run_experiment
from b_fjsp.learning.ppo import PPOConfig
from b_fjsp.learning.run_logging import RunLogger
from b_fjsp.learning.trainer import BusinessPPOTrainer
from validate_b_fjsp_experiment import validate_output

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp"


class ExperimentTests(unittest.TestCase):
    """每项测试验证一条记录、比较或评估预算约定。"""
    @classmethod
    def setUpClass(cls):
        """载入固定 demo，测试不改写原始数据。"""
        cls.instances = [load_instance(p) for p in sorted(ROOT.glob("*/instance.json"))]
        cls.schema = FeatureSchema.fit(cls.instances)

    def test_json_and_csv_preserve_decimal_and_failure(self):
        """精确小数以文本保存，失败目标留空，禁止覆盖已有运行目录。"""
        with TemporaryDirectory() as directory:
            logger = RunLogger(directory, {"weight": Decimal("0.1")})
            logger.append_json("updates.jsonl", {"value": Decimal("0.123456789123456789")})
            self.assertEqual(read_jsonl(Path(directory) / "updates.jsonl")[0]["value"], "0.123456789123456789")
            logger.append_evaluation("evaluations.csv", {"complete": False, "f1": None, "f2": None,
                                                       "remaining_qty_kg": {"O": Decimal(2)}})
            row = read_csv(Path(directory) / "evaluations.csv")[0]
            self.assertEqual(row["f1"], "")
            self.assertEqual(json.loads(row["remaining_qty_kg"]), {"O": "2"})
            with self.assertRaises(FileExistsError):
                RunLogger(directory, {})

    def test_log_rejects_nan_and_unknown_fields(self):
        """非法诊断值必须显式报错，不能静默写入不规范 JSON 或丢字段。"""
        with TemporaryDirectory() as directory:
            logger = RunLogger(directory, {})
            with self.assertRaises(ValueError):
                logger.append_json("updates.jsonl", {"value": float("nan")})
            with self.assertRaises(ValueError):
                logger.append_evaluation("evaluations.csv", {"unknown": 1})

    def test_lexicographic_comparison_and_failure(self):
        """F1 优先，F1 为零时也只比较精确值，两个失败结果单独标记。"""
        first = dict(complete=True, f1=Decimal(0), f2=Decimal(100))
        second = dict(complete=True, f1=Decimal(".01"), f2=Decimal(1))
        self.assertEqual(compare_results(first, second), "win")
        self.assertEqual(compare_results(first, dict(first)), "tie")
        self.assertEqual(compare_results(dict(complete=False), first), "loss")
        self.assertEqual(compare_results(dict(complete=False), dict(complete=False)), "both_failed")

    def test_all_rules_and_random_use_valid_candidates(self):
        """所有规则在当前实例上都完成合法排程，并有完整运行成本。"""
        instance = self.instances[3]
        for method in (*RULE_METHODS, "random"):
            with self.subTest(method=method):
                rows = benchmark_trials(instance, RewardConfig(), CandidateConfig(),
                                        EpisodeConfig(), method, attempts=1, seed=3)
                self.assertTrue(rows[0]["complete"])
                self.assertTrue(rows[0]["independent_valid"])
                self.assertGreater(rows[0]["elapsed_seconds"], 0)
                self.assertGreater(rows[0]["candidate_total"], 0)

    def test_rules_match_defined_sorting(self):
        """换洗目标规则最小化 delta_f1，装载优先按有效锅容量比较。"""
        instance = self.instances[3]
        obs, _ = BusinessSchedulingEnv(instance).reset()
        index = choose_rule(instance, obs, "f1_increment", random.Random(0))
        self.assertEqual(obs.candidates[index].delta_f1,
                         min(c.delta_f1 for i, c in enumerate(obs.candidates) if obs.action_mask[i]))
        index = choose_rule(instance, obs, "load_priority", random.Random(0))
        self.assertTrue(obs.action_mask[index])
        with self.assertRaises(ValueError):
            choose_rule(instance, obs, "bad", random.Random(0))

    def test_seed_reproducibility_and_rng_isolation(self):
        """逐实例、逐轨迹种子固定，随机策略不改变训练随机流。"""
        instance = self.instances[0]
        rng = torch.get_rng_state().clone()
        first = benchmark_trials(instance, RewardConfig(), CandidateConfig(), EpisodeConfig(),
                                 "random", attempts=3, seed=7)
        second = benchmark_trials(instance, RewardConfig(), CandidateConfig(), EpisodeConfig(),
                                  "random", attempts=3, seed=7)
        for a, b in zip(first, second):
            for key in a:
                if key != "elapsed_seconds":
                    self.assertEqual(a[key], b[key])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertNotEqual(evaluation_seed(7, "A", 0), evaluation_seed(7, "A", 1))

    def test_failed_trials_remain_visible_and_costs_sum(self):
        """全失败的完整目标留空，best-of-K 仍记录全部尝试及总时间。"""
        rows = benchmark_trials(self.instances[0], RewardConfig(), CandidateConfig(),
                                 EpisodeConfig(max_steps=0), "random", attempts=3, seed=0)
        result = summarize_trials(rows, method="random_sample")
        self.assertFalse(result["complete"])
        self.assertIsNone(result["f1"])
        self.assertEqual(result["trials"], 3)
        self.assertEqual(result["valid_trials"], 0)
        self.assertAlmostEqual(result["elapsed_seconds"], sum(r["elapsed_seconds"] for r in rows))

    def test_plot_missing_success_has_gap(self):
        """失败评估点显示空缺，不能变成零或直接连接前后成功点。"""
        rows = [dict(stage="stage1", method="ppo_greedy", instance_id="A", seed="0",
                     samples=str(i), complete="False" if i == 1 else "True", f1="" if i == 1 else "0.5")
                for i in range(3)]
        points = metric_series(rows, "stage1", "ppo_greedy", "f1")
        self.assertEqual(len(points), 3)
        self.assertTrue(math.isnan(points[1][1]))

    def test_multiple_seeds_are_aggregated_equally(self):
        """每个种子先按实例汇总，种子病例数不同也不改变种子权重。"""
        rows = []
        for seed, values in (("0", [0, 0, 0]), ("1", [2])):
            for value in values:
                rows.append(dict(stage="stage1", method="ppo_greedy", instance_id=str(value),
                                 seed=seed, samples="10", complete="True", f1=str(value)))
        point = metric_series(rows, "stage1", "ppo_greedy", "f1")[0]
        self.assertEqual(point, (10, 1, 0, 2))

    def test_training_callback_and_interval_preserve_episode_totals(self):
        """间隔评估减少评估次数，跨 rollout 回合仍保留累计奖励分解。"""
        trainer = BusinessPPOTrainer([self.instances[2]], encoder_config=EncoderConfig(hidden_dim=16),
                                     ppo_config=PPOConfig(epochs=1, minibatch_size=2), evaluation_attempts=1)
        events = []
        trainer.train(2, 2, evaluation_interval=5,
                      on_update=lambda current, log, rollout, evaluation: events.append((log, rollout, evaluation)))
        self.assertIsNone(events[0][2])
        self.assertIsNotNone(events[1][2])
        episode = events[1][1].episodes[0]
        self.assertEqual(episode["steps"], 3)
        self.assertAlmostEqual(episode["objective_reward"] + episode["failure_reward"],
                               episode["cumulative_reward"])
        self.assertGreater(episode["elapsed_seconds"], 0)
        self.assertGreater(episode["candidate_total"], 0)

    def test_full_short_experiment_all_demos(self):
        """单种子每阶段一次更新，核对完整对照、结果来源和七张曲线。"""
        with TemporaryDirectory() as directory:
            config = ExperimentConfig(stage1_updates=1, stage2_updates=1, search_attempts=2)
            run_experiment(self.instances, directory, config,
                           encoder_config=EncoderConfig(hidden_dim=16, category_dim=4),
                           reference_metrics=load_reference_metrics(self.instances, ROOT))
            result = validate_output(directory, 7)
            self.assertEqual(result["updates"], 2)
            self.assertEqual(result["curves"], 7)
            rows = read_csv(Path(directory) / "seed_0" / "evaluations.csv")
            for row in rows:
                if row["method"] == "ppo_sample":
                    self.assertEqual(row["trajectory_budget"], "2")
                if row["method"] == "final_combined":
                    self.assertEqual(row["budget_class"], "composite")
                    self.assertGreater(float(row["baseline_preparation_seconds"]), 0)
                    self.assertGreater(float(row["elapsed_seconds"]), float(row["baseline_preparation_seconds"]))
            self.assertTrue(any(r["cached"] == "True" for r in rows))
            self.assertTrue(any(r["reference_f1"] for r in rows))
            status = json.loads((Path(directory) / "seed_0" / "run_status.json").read_text())
            self.assertEqual(status["status"], "completed")
            with self.assertRaises(FileExistsError):
                run_experiment(self.instances, directory, config)

    def test_config_rejects_accidental_invalid_budget(self):
        """种子与长度须明确有效，默认配置仅单种子两次更新。"""
        self.assertEqual(ExperimentConfig().seeds, (0,))
        self.assertEqual(ExperimentConfig().stage1_updates, 2)
        for kwargs in (dict(seeds=(0, 0)), dict(stage1_updates=0), dict(search_attempts=True)):
            with self.assertRaises(ValueError):
                ExperimentConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
