"""训练日志、规则对照、曲线及短实验的正确性测试。"""
from decimal import Decimal
from dataclasses import replace
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from b_fjsp import BusinessSchedulingEnv, CandidateConfig, EpisodeConfig, F1Baseline, RewardConfig, load_instance
from b_fjsp.encoding import EncoderConfig, FeatureSchema
from b_fjsp.learning.baselines import (RULE_METHODS, benchmark_trials, choose_rule,
                                      compare_results, evaluation_seed, select_final_schedule, summarize_trials)
from b_fjsp.gantt import export_experiment_gantts
from b_fjsp.learning.curves import generate_curves, metric_series, read_csv, read_jsonl
from b_fjsp.learning.experiment import ExperimentConfig, load_reference_metrics, run_experiment
from b_fjsp.learning.ppo import PPOConfig
from b_fjsp.learning.run_logging import RunLogger
from b_fjsp.learning.trainer import BusinessPPOTrainer, ScheduleSolution
from b_fjsp.schedule_validator import validate_schedule
from b_fjsp.dataset import business_fingerprint, build_test_instances
from b_fjsp.learning.checkpoint import instance_signature
from b_fjsp.learning.generalization import check_holdout, evaluate_generalization
from train_b_fjsp_ppo import load_instances
from validate_b_fjsp_schedule import build_reference_schedules
from validate_b_fjsp_experiment import validate_output

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp" / "train"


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
        def without_timings(value):
            """新增诊断包含真实耗时；复现性比较保留所有非耗时字段。"""
            if isinstance(value, dict):
                return {k: without_timings(v) for k, v in value.items() if not k.endswith("_seconds")}
            return value
        instance = self.instances[0]
        rng = torch.get_rng_state().clone()
        first = benchmark_trials(instance, RewardConfig(), CandidateConfig(), EpisodeConfig(),
                                 "random", attempts=3, seed=7)
        second = benchmark_trials(instance, RewardConfig(), CandidateConfig(), EpisodeConfig(),
                                  "random", attempts=3, seed=7)
        for a, b in zip(first, second):
            for key in a:
                if key != "elapsed_seconds":
                    self.assertEqual(without_timings(a[key]), without_timings(b[key]))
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
                    self.assertEqual(row["trajectory_budget"], "3")
                    self.assertEqual(row["selection_protocol"], "greedy_sample_sinter_v1")
                    self.assertTrue(row["selected_candidate_id"])
            # 自动导出必须读取已保存的精确交付；一旦重新采样，本测试立即失败。
            with patch("b_fjsp.gantt.benchmark_trials", side_effect=AssertionError("甘特图不能另选一次")):
                charts = export_experiment_gantts(directory, self.instances)
            chart_data = json.loads((charts / "gantt_data.json").read_text())
            final = {r["instance_id"]: r for r in rows if r["stage"] == "stage2"
                     and r["method"] == "final_combined" and r["update"] == "1"}
            self.assertEqual(len(chart_data["cases"]), 7)
            for case in chart_data["cases"]:
                row = final[case["id"]]
                self.assertEqual(case["source"], row["source"])
                self.assertEqual(case["parent_source"] or "", row["parent_source"])
                self.assertEqual(Decimal(case["f1"]), Decimal(row["f1"]))
                self.assertEqual(Decimal(case["f2"]), Decimal(row["f2"]))
                self.assertTrue(case["recorded_metrics_match"])
                self.assertTrue((charts / case["id"] / "gantt.png").is_file())
            self.assertTrue(read_jsonl(Path(directory)/"seed_0"/"selection_audit.jsonl"))
            self.assertTrue(any(r["cached"] == "True" for r in rows))
            self.assertTrue(any(r["reference_f1"] for r in rows))
            status = json.loads((Path(directory) / "seed_0" / "run_status.json").read_text())
            self.assertEqual(status["status"], "completed")
            with self.assertRaises(FileExistsError):
                run_experiment(self.instances, directory, config)

    def final_fixture(self, offset=0):
        """用常规案例构造可控的完整方案，整体延后可形成确定的劣解。"""
        instance, scenarios = build_reference_schedules(ROOT/"01_regular")
        tasks = scenarios[0][1]
        if offset:
            tasks = tuple(replace(t, occupation_start_min=t.occupation_start_min+offset,
                production_end_min=t.production_end_min+offset, release_min=t.release_min+offset,
                phases=tuple(replace(p, start_min=p.start_min+offset, end_min=p.end_min+offset) for p in t.phases),
                members=tuple(replace(m, flow_ready_min=m.flow_ready_min+offset) for m in t.members)) for t in tasks)
        report = validate_schedule(instance, tasks)
        self.assertTrue(report.valid and report.complete)
        return instance, ScheduleSolution(instance.config.instance_id, tasks, report, "test_baseline")

    def trajectory(self, tasks, method="ppo_greedy", *, complete=True, trial=0):
        """构造选优器输入，只提供状态与轨迹编号，目标必须由独立验收重算。"""
        return dict(method=method, complete=complete, trial=trial, trial_seed=123,
                    episode_status="COMPLETED" if complete else "F1_TARGET_EXHAUSTED"), tasks

    def test_final_selection_includes_greedy_and_preserves_trial_source(self):
        """采样失败时可选贪心；采样更优时保留其原始轨迹编号与种子。"""
        instance, baseline = self.final_fixture(500)
        _, best = self.final_fixture()
        _, middle = self.final_fixture(100)
        with patch("b_fjsp.learning.baselines.ready_priority_sintering",
                   side_effect=lambda instance, tasks: SimpleNamespace(tasks=tasks)):
            greedy = select_final_schedule(instance, baseline,
                [self.trajectory(best.tasks), self.trajectory((), "ppo_sample", complete=False)], RewardConfig())
            self.assertEqual(greedy.winner.source, "ppo_greedy")
            self.assertEqual(greedy.valid_trajectories, 1)
            self.assertEqual(greedy.trajectory_count, 2)
            sampled = select_final_schedule(instance, baseline,
                [self.trajectory(middle.tasks), self.trajectory(best.tasks, "ppo_sample", trial=2)], RewardConfig())
            self.assertEqual(sampled.winner.source, "ppo_sample")
            self.assertEqual(sampled.winner.trial, 2)
            self.assertEqual(sampled.winner.trial_seed, 123)

    def test_sintering_runs_on_every_valid_model_schedule(self):
        """基准、贪心和每条有效采样都重排，模型后处理改善时记录父来源。"""
        instance, baseline = self.final_fixture(500)
        _, best = self.final_fixture()
        _, sample = self.final_fixture(100)
        result = select_final_schedule(instance, baseline,
            [self.trajectory(best.tasks), self.trajectory(sample.tasks, "ppo_sample"),
             self.trajectory((), "ppo_sample", complete=False, trial=1)], RewardConfig())
        self.assertEqual(result.postprocess_attempts, 3)
        self.assertEqual(len(result.postprocessed), 3)
        self.assertEqual(result.winner.source, "ready_sinter")
        self.assertEqual(result.winner.parent_source, "ppo_greedy")
        self.assertEqual(result.winner.key[1], 470)
        self.assertTrue(result.winner.report.valid and result.winner.report.complete)

    def test_postprocess_failure_or_worse_result_keeps_original(self):
        """重排失败、非法或目标更差时，原始完整排程仍可交付。"""
        instance, baseline = self.final_fixture(500)
        _, best = self.final_fixture()
        _, worse = self.final_fixture(1000)
        for replacement in (ValueError("有限日历耗尽"), SimpleNamespace(tasks=()), SimpleNamespace(tasks=worse.tasks)):
            kwargs = dict(side_effect=replacement) if isinstance(replacement, Exception) else dict(return_value=replacement)
            with patch("b_fjsp.learning.baselines.ready_priority_sintering", **kwargs):
                result = select_final_schedule(instance, baseline, [self.trajectory(best.tasks)], RewardConfig())
            self.assertEqual(result.winner.source, "ppo_greedy")
            self.assertEqual(result.winner.key, best.key)

    def test_invalid_and_over_cap_candidates_are_rejected(self):
        """完整标记不能绕过独立校验，超过冻结上限的完整方案也不能入选。"""
        instance, baseline = self.final_fixture()
        result = select_final_schedule(instance, baseline, [self.trajectory(())], RewardConfig())
        rejected = [a for a in result.audit if a["source"] == "ppo_greedy"]
        self.assertEqual(rejected[0]["reason"], "independent_validation_failed")
        instance, scenarios = build_reference_schedules(ROOT/"07_mixed_routes")
        good, bad = scenarios[0][1], scenarios[1][1]
        report = validate_schedule(instance, good)
        baseline = ScheduleSolution(instance.config.instance_id, good, report, "test_baseline")
        config = RewardConfig(stage="stage2", baseline=F1Baseline(instance.config.instance_id,
            instance.config.rule_version, instance.config.objective, report.recomputed_metrics["f1"]))
        result = select_final_schedule(instance, baseline, [self.trajectory(bad)], config)
        self.assertIn("f1_limit_exceeded", [a.get("reason") for a in result.audit])
        self.assertLessEqual(result.winner.key[0], config.baseline.f1_limit)

    def test_config_rejects_accidental_invalid_budget(self):
        """种子与长度须明确有效，默认配置仅单种子两次更新。"""
        self.assertEqual(ExperimentConfig().seeds, (0,))
        self.assertEqual(ExperimentConfig().stage1_updates, 2)
        for kwargs in (dict(seeds=(0, 0)), dict(stage1_updates=0), dict(search_attempts=True)):
            with self.assertRaises(ValueError):
                ExperimentConfig(**kwargs)

    def test_train_test_split_and_all_holdout_witnesses(self):
        """根目录默认只加载训练集，十个留出实例与训练内容分离且可行。"""
        train = load_instances(ROOT.parent)
        test = load_instances(ROOT.parent/"test")
        self.assertEqual(len(train), 7)
        self.assertEqual(len(test), 10)
        self.assertEqual(len(load_reference_metrics(train, ROOT.parent)), 7)
        metadata = dict(training_ids=[i.config.instance_id for i in train], validation_ids=[],
                        instance_signatures={i.config.instance_id:instance_signature(i) for i in train})
        check_holdout(test, metadata)
        self.assertEqual(max(len(i.jobs_by_id) for i in test), 18)
        for instance in test:
            folder = ROOT.parent/"test"/instance.config.instance_id
            from b_fjsp.learning.checkpoint import task_from_dict
            witness = json.loads((folder/"feasible_schedule.json").read_text())
            report = validate_schedule(instance, [task_from_dict(t) for t in witness["tasks"]])
            self.assertTrue(report.valid and report.complete)

    def test_holdout_generator_is_reproducible_and_does_not_overwrite_train(self):
        """同种子复现现有测试集，训练源文件保持原样，禁止重复覆盖。"""
        before = {p:p.read_bytes() for p in ROOT.glob("*/instance.json")}
        with TemporaryDirectory() as folder:
            output = Path(folder)/"test"
            manifest = build_test_instances(ROOT, output)
            self.assertEqual(manifest, json.loads((ROOT.parent/"test/manifest.json").read_text()))
            for entry in manifest["instances"]:
                relative = Path(entry["instance_id"])/"instance.json"
                self.assertEqual((output/relative).read_bytes(), (ROOT.parent/"test"/relative).read_bytes())
            with self.assertRaises(FileExistsError):
                build_test_instances(ROOT, output)
        self.assertTrue(all(path.read_bytes() == content for path,content in before.items()))
        with self.assertRaises(ValueError):
            build_test_instances(ROOT, ROOT)

    def test_holdout_rejects_seen_id_renamed_content_and_duplicates(self):
        """仅改实例编号不能伪造泛化数据，重复留出内容和缺少训练签名也应拒绝。"""
        original = self.instances[0]
        renamed = replace(original, config=replace(original.config, instance_id="renamed", name="renamed"))
        metadata = dict(training_ids=[original.config.instance_id],
                        instance_signatures={original.config.instance_id:instance_signature(original)})
        for instances in ([original], [renamed]):
            with self.assertRaises(ValueError):
                check_holdout(instances, metadata)
        test = load_instances(ROOT.parent/"test")[:1]
        with self.assertRaises(ValueError):
            check_holdout(test+test, metadata)
        with self.assertRaises(ValueError):
            check_holdout(test, {})

    def test_generalization_freezes_model_schema_rng_and_ignores_witness(self):
        """全新图规模和类别仅推理，不拟合词表、不更新 Adam、不读取证明排程。"""
        instance, baseline = self.final_fixture()
        trainer = BusinessPPOTrainer([instance], stage="stage2",
            baseline_solutions={instance.config.instance_id:baseline},
            encoder_config=EncoderConfig(hidden_dim=16, category_dim=4), evaluation_attempts=1)
        heldout = load_instances(ROOT.parent/"test")
        selected = [heldout[0], heldout[-1]]
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder)/"source.pt"
            trainer.save(checkpoint)
            checkpoint_before = checkpoint.read_bytes()
            rng = torch.get_rng_state().clone()
            python_rng = random.getstate()
            original_read = Path.read_text

            def safe_read(path, *args, **kwargs):
                """读取证明文件将直接让测试失败，确保评估没有使用数据构造答案。"""
                if path.name == "feasible_schedule.json":
                    raise AssertionError("评估器不能读取可行性证明")
                return original_read(path, *args, **kwargs)

            with patch.object(FeatureSchema, "fit", side_effect=AssertionError("不能重建测试词表")), \
                    patch("torch.optim.Adam.step", side_effect=AssertionError("不能更新模型")), \
                    patch.object(Path, "read_text", safe_read):
                result = evaluate_generalization(checkpoint, selected, Path(folder)/"evaluation", attempts=1)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(python_rng, random.getstate())
            self.assertEqual(checkpoint_before, checkpoint.read_bytes())
            self.assertEqual(result["final_complete"], 2)
            self.assertTrue(result["model_unchanged"])
            self.assertGreaterEqual(result["algorithm_seconds"], 0)
            self.assertGreaterEqual(result["chart_seconds"], 0)
            directory = Path(folder)/"evaluation"
            self.assertFalse(list(directory.rglob("*.pt")))
            manifest = json.loads((directory/"run_config.json").read_text())
            self.assertEqual(manifest["schema"], trainer.schema.to_json())
            self.assertGreater(manifest["unknown_categories"][selected[-1].config.instance_id]["material_type"], 0)
            self.assertTrue((directory/"gantt/index.html").exists())
            self.assertTrue((directory/"report.md").exists())

    def test_unified_entry_evaluation_mode_never_starts_training(self):
        """同一运行入口切换评估模式后直接调用泛化模块，不生成训练更新。"""
        import run_b_fjsp_experiment as entry
        test = load_instances(ROOT.parent/"test")[:1]
        answer = dict(greedy_complete=0, instances={"case":{}}, valid_samples=0, total_samples=1,
                      gantt="gantt/index.html", algorithm_seconds=2.5, chart_seconds=1.2)
        with patch.object(entry, "MODE", "evaluate"), \
                patch.object(entry, "load_instances", return_value=test), \
                patch.object(entry, "evaluate_generalization", return_value=answer) as evaluator, \
                patch.object(entry, "run_experiment", side_effect=AssertionError("评估不能启动训练")), \
                patch("builtins.print") as printer:
            entry.main()
        self.assertEqual(evaluator.call_args.args[1], test)
        output = "\n".join(str(call.args[0]) for call in printer.call_args_list)
        self.assertIn("泛化算法耗时：2.50 秒", output)
        self.assertIn("甘特图导出耗时：1.20 秒", output)
        self.assertIn("本次泛化调用总耗时", output)


if __name__ == "__main__":
    unittest.main()
