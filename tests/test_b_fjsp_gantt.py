"""甘特图导出的时间、成员、来源和离线数据边界测试。"""
import csv
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from b_fjsp import CandidateConfig, EpisodeConfig, RewardConfig
from b_fjsp.gantt import (case_payload, check_recorded_metrics, export_csv,
                          export_gantt, export_experiment_gantts, render_html, render_static, source_label, timestamp)
from b_fjsp.learning.baselines import benchmark_trials
from b_fjsp.schedule_validator import validate_schedule
from validate_b_fjsp_schedule import build_reference_schedules

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp" / "train"


class GanttTests(unittest.TestCase):
    """使用真实参考任务验收导出，不依赖用户训练目录或再次训练。"""

    @classmethod
    def setUpClass(cls):
        """载入七例十组完整参考排程，保持原文件不变。"""
        cls.fixtures = [build_reference_schedules(p.parent)
                        for p in sorted(ROOT.glob("*/instance.json"))]

    def test_payload_preserves_all_reference_tasks(self):
        """前端数值、精确目标、初始状态及成员工单归属均来自已验收任务。"""
        for instance, scenarios in self.fixtures:
            for _, tasks, _, _ in scenarios:
                report = validate_schedule(instance, tasks)
                self.assertTrue(report.valid and report.complete)
                case = case_payload(instance, tasks, report, source="policy_sample", trial=0,
                                    trial_count=4, valid_trials=4, recorded=True)
                self.assertEqual(case["f2"], str(report.recomputed_metrics["f2"]))
                self.assertEqual(len(case["tasks"]), len(tasks))
                originals = {t.task_id: t for t in tasks}
                for task in case["tasks"]:
                    original = originals[task["task_id"]]
                    self.assertEqual(task["release_min"], float(original.release_min))
                    self.assertEqual(len(task["phases"]), len(original.phases))
                    for member in task["members"]:
                        self.assertEqual(member["job_id"],
                                         instance.operations_by_id[member["operation_id"]].job_id)
                self.assertEqual(len(case["initial_operations"]),
                                 len(instance.operation_initial_states_by_id))
                self.assertGreaterEqual(case["span"], max(float(t.release_min) for t in tasks))
                json.dumps(case, ensure_ascii=False)

    def test_csv_times_quantities_and_phases(self):
        """CSV 保留精确相对分钟、全部批次成员以及带时区的绝对时间。"""
        with TemporaryDirectory() as folder:
            for instance, scenarios in self.fixtures:
                tasks = scenarios[0][1]
                export_csv(instance, tasks, folder)
                with (Path(folder) / "tasks.csv").open(encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), len(tasks))
                for task, row in zip(tasks, rows):
                    self.assertEqual(Decimal(row["release_min"]), task.release_min)
                    self.assertEqual(row["production_end_time"], timestamp(instance, task.production_end_min))
                    for phase in task.phases:
                        self.assertEqual(Decimal(row[phase.kind + "_work_min"]), phase.work_min)
                with (Path(folder) / "members.csv").open(encoding="utf-8-sig", newline="") as handle:
                    members = list(csv.DictReader(handle))
                expected = [(t.task_id, m.operation_id, m.qty_kg, m.flow_ready_min)
                            for t in tasks for m in t.members]
                actual = [(m["task_id"], m["operation_id"], Decimal(m["qty_kg"]),
                           Decimal(m["flow_ready_min"])) for m in members]
                self.assertEqual(actual, expected)
        self.assertEqual(timestamp(self.fixtures[0][0], 60), "2026-01-05T09:00:00+08:00")

    def test_html_escapes_script_boundary_and_needs_no_network(self):
        """业务名称不能结束 JSON 脚本，离线页面不引用外部脚本或样式。"""
        data = {"name": "中文</script><script>alert(1)</script>", "cases": []}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "index.html"
            render_html(data, path)
            html = path.read_text(encoding="utf-8")
        payload = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)[1]
        self.assertNotIn("<", payload)
        self.assertEqual(json.loads(payload), data)
        self.assertNotIn("__GANTT_DATA__", html)
        self.assertNotRegex(html, r'<(?:script|link)\b[^>]*(?:src|href)=')

    def test_metrics_require_unique_complete_matching_record(self):
        """缺失日志显式标记，错误目标、重复记录和原结果不完整必须阻止导出。"""
        values = {"f1": Decimal("0.2"), "f2": Decimal("100.123456789")}
        with TemporaryDirectory() as folder:
            self.assertFalse(check_recorded_metrics(folder, "case", "stage2", 50, values))
            path = Path(folder) / "evaluations.csv"
            row = dict(instance_id="case", stage="stage2", update=50, method="final_combined",
                       complete="True", f1="0.2", f2="100.123456789")
            for alteration, copies, raises in (({}, 1, False), ({"f2": "101"}, 1, True),
                                               ({"complete": "False"}, 1, True), ({}, 2, True)):
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=row)
                    writer.writeheader()
                    writer.writerows([{**row, **alteration}] * copies)
                if raises:
                    with self.assertRaises(ValueError):
                        check_recorded_metrics(folder, "case", "stage2", 50, values)
                else:
                    self.assertTrue(check_recorded_metrics(folder, "case", "stage2", 50, values))

    def test_final_source_is_checked_and_labelled(self):
        """相同指标但来源被篡改也须拒绝，烧结重排展示模型父来源。"""
        values = {"f1": Decimal(".2"), "f2": Decimal("100")}
        with TemporaryDirectory() as folder:
            row = dict(instance_id="case", stage="stage2", update=50, method="final_combined",
                       complete="True", f1=".2", f2="100", source="ready_sinter",
                       parent_source="ppo_greedy", selected_candidate_id="ready_sinter:ppo_greedy:0",
                       selected_trial="", selection_protocol="greedy_sample_sinter_v1")
            with (Path(folder)/"evaluations.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)
            provenance = {key: row[key] for key in ("source", "parent_source", "selected_candidate_id", "selection_protocol")}
            self.assertTrue(check_recorded_metrics(folder, "case", "stage2", 50, values, provenance))
            with self.assertRaises(ValueError):
                check_recorded_metrics(folder, "case", "stage2", 50, values, dict(provenance, source="ppo_sample"))
        self.assertEqual(source_label("ready_sinter", parent_source="ppo_greedy"), "烧结重排 · PPO 贪心")
        self.assertIn("第 3 条", source_label("ready_sinter", trial=2, parent_source="ppo_sample"))

    def test_trial_callback_exposes_actual_schedules(self):
        """回调与每次轨迹一一对应，任务经独立重算后的指标与评估行一致。"""
        instance = self.fixtures[0][0]
        captured = []
        rows = benchmark_trials(instance, RewardConfig(), CandidateConfig(), EpisodeConfig(),
                                "earliest_release", attempts=2, seed=2026,
                                on_schedule=lambda tasks, report: captured.append((tasks, report)))
        self.assertEqual(len(captured), len(rows))
        for row, (tasks, report) in zip(rows, captured):
            self.assertTrue(report.valid and report.complete)
            self.assertEqual(validate_schedule(instance, tasks).recomputed_metrics["f2"], row["f2"])

    def test_export_preserves_baseline_or_policy_source(self):
        """策略失败时导出保留基准，策略成功且同分时选策略，两个分支都独立验收。"""
        instance, scenarios = self.fixtures[0]
        tasks = scenarios[0][1]
        report = validate_schedule(instance, tasks)
        values = report.recomputed_metrics
        trainer = SimpleNamespace(policy=Mock(), reward_configs={instance.config.instance_id: None},
                                  candidate_config=None, episode_config=None,
                                  baselines={instance.config.instance_id: SimpleNamespace(
                                      tasks=tasks, key=(values["f1"], values["f2"]))},
                                  stage="stage2", updater=SimpleNamespace(update_count=50))
        with TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "run_config.json").write_text(json.dumps({"experiment": {
                "search_attempts": 1, "evaluation_seed": 2026}}), encoding="utf-8")
            for success in (False, True):
                def replay(*args, **kwargs):
                    """模拟评估边界，传回真实参考任务，校验和落盘仍执行生产代码。"""
                    kwargs["on_schedule"](tasks, report)
                    return [dict(complete=success, method="ppo_sample", f1=values["f1"],
                                 f2=values["f2"], elapsed_seconds=0, candidate_total=0, feasible_total=0)]
                with patch("b_fjsp.gantt.BusinessPPOTrainer.from_checkpoint", return_value=trainer), \
                        patch("b_fjsp.gantt.benchmark_trials", side_effect=replay):
                    output = export_gantt(run, [instance])
                data = json.loads((output / "gantt_data.json").read_text(encoding="utf-8"))
                case = data["cases"][0]
                self.assertEqual(case["source"], "policy_sample" if success else "retained_baseline")
                self.assertEqual(case["selected_trial"], 0 if success else None)
                for name in ("gantt.png", "tasks.csv", "members.csv", "schedule.json"):
                    self.assertTrue((output / instance.config.instance_id / name).is_file())
                self.assertTrue((output / "index.html").is_file())

    def test_rejects_empty_duplicate_and_path_like_ids(self):
        """在读取 checkpoint 和创建输出前拒绝空输入、重名与目录跳转。"""
        instance = self.fixtures[0][0]
        bad = replace(instance, config=replace(instance.config, instance_id="../outside"))
        for instances in ([], [instance, instance], [bad]):
            with self.assertRaises(ValueError):
                export_gantt("not-a-run", instances)

    def test_automatic_export_single_and_multiple_seeds(self):
        """统一入口覆盖所有种子，单种子直接打开交互图，多种子导航准确链接。"""
        instance = self.fixtures[0][0]
        for seeds in ((0,), (1, 3)):
            with TemporaryDirectory() as folder:
                root = Path(folder)
                for seed in seeds:
                    directory = root / f"seed_{seed}"
                    directory.mkdir()
                    (directory / "run_config.json").write_text("{}")

                def export(run, instances, *, checkpoint_name, output_directory):
                    """模拟底层成功导出，真实单例图表内容由前面的测试覆盖。"""
                    self.assertEqual(tuple(instances), (instance,))
                    self.assertEqual(checkpoint_name, "stage2_latest.pt")
                    output_directory.mkdir(parents=True, exist_ok=True)
                    (output_directory / "index.html").write_text("交互甘特图")
                    return output_directory

                with patch("b_fjsp.gantt.export_gantt", side_effect=export) as exporter:
                    output = export_experiment_gantts(root, [instance])
                self.assertEqual(exporter.call_count, len(seeds))
                self.assertTrue((output / "index.html").is_file())
                if len(seeds) == 1:
                    self.assertEqual((output / "index.html").read_text(), "交互甘特图")
                else:
                    html = (output / "index.html").read_text()
                    for seed in seeds:
                        self.assertIn(f'seed_{seed}/index.html', html)
                        self.assertTrue((output / f"seed_{seed}" / "index.html").is_file())

    def test_training_entry_automatically_calls_gantt_export(self):
        """主训练入口完成曲线后必须导出甘特图，日常运行无需额外脚本。"""
        import run_b_fjsp_experiment as entry
        instance = self.fixtures[0][0]
        with TemporaryDirectory() as folder, \
                patch.object(entry, "MODE", "train"), \
                patch.object(entry, "OUTPUT_ROOT", Path(folder)), \
                patch.object(entry, "load_instances", return_value=[instance]), \
                patch.object(entry, "load_reference_metrics", return_value={}), \
                patch.object(entry, "run_experiment", return_value=(Path(folder)/"seed_0",)) as train, \
                patch.object(entry, "generate_curves", return_value=[]), \
                patch.object(entry, "export_experiment_gantts", return_value=Path(folder)/"gantt") as export, \
                patch("builtins.print") as printer:
            entry.main()
            run = train.call_args.args[1]
            export.assert_called_once_with(run, [instance])
            output = "\n".join(str(call.args[0]) for call in printer.call_args_list)
            self.assertIn("训练算法耗时", output)
            self.assertIn("学习曲线和甘特图导出耗时", output)
            self.assertIn("本次训练调用总耗时", output)

    def test_training_duration_prints_before_plot_failure(self):
        """即使后续绘图失败，训练结束耗时也应已经刷新到控制台。"""
        import run_b_fjsp_experiment as entry
        with patch.object(entry, "MODE", "train"), \
                patch.object(entry, "load_instances", return_value=[self.fixtures[0][0]]), \
                patch.object(entry, "load_reference_metrics", return_value={}), \
                patch.object(entry, "run_experiment", return_value=()), \
                patch.object(entry, "generate_curves", side_effect=RuntimeError("绘图失败")), \
                patch("builtins.print") as printer:
            with self.assertRaises(RuntimeError):
                entry.main()
        messages = [call for call in printer.call_args_list if "训练算法耗时" in str(call.args[0])]
        self.assertEqual(len(messages), 1)
        self.assertTrue(messages[0].kwargs["flush"])

    def test_train_evaluate_uses_each_new_model_after_training(self):
        """串联模式逐种子使用本次模型，保持训练先于读取测试集，且打印整体耗时。"""
        import run_b_fjsp_experiment as entry
        train, test = [self.fixtures[0][0]], [self.fixtures[1][0]]
        order = []

        def load(path):
            """记录数据读取顺序，训练阶段不得提前加载 test。"""
            order.append("test" if path == entry.TEST_PATH else "train")
            return test if path == entry.TEST_PATH else train

        def training(instances, directory, *args, **kwargs):
            """模拟两个种子的训练完成，返回本次实际生成的模型目录。"""
            order.append("trained")
            return directory/"seed_0", directory/"seed_2"

        answer = dict(greedy_complete=0, instances={"case":{}}, valid_samples=0, total_samples=1, gantt="gantt/index.html")
        with TemporaryDirectory() as folder, \
                patch.object(entry, "MODE", "train_evaluate"), \
                patch.object(entry, "OUTPUT_ROOT", Path(folder)), \
                patch.object(entry, "load_instances", side_effect=load), \
                patch.object(entry, "load_reference_metrics", return_value={}), \
                patch.object(entry, "run_experiment", side_effect=training) as trainer, \
                patch.object(entry, "generate_curves", return_value=[]), \
                patch.object(entry, "export_experiment_gantts", return_value=Path(folder)/"gantt"), \
                patch.object(entry, "evaluate_generalization", return_value=answer) as evaluator, \
                patch("builtins.print") as printer:
            entry.main()
        directory = trainer.call_args.args[1]
        self.assertEqual(order, ["train", "trained", "test", "test"])
        self.assertEqual(evaluator.call_count, 2)
        for call, seed in zip(evaluator.call_args_list, ("seed_0", "seed_2")):
            self.assertEqual(call.args[0], directory/seed/entry.POST_TRAIN_CHECKPOINT)
            self.assertEqual(call.args[2], directory/"generalization"/seed)
            self.assertEqual(call.args[1], test)
        self.assertTrue(any("本次训练＋泛化总耗时" in str(c.args[0]) for c in printer.call_args_list))

    def test_alternate_training_entry_prints_stage_and_total_duration(self):
        """底层训练入口也须打印两个阶段和完整调用耗时，防止入口不同而遗漏。"""
        import train_b_fjsp_ppo as entry
        first, second = Mock(stage="stage1"), Mock(stage="stage2")
        first.train.return_value = second.train.return_value = []
        first.to_stage2.return_value = second
        second.evaluate.return_value = dict(solutions={})
        with patch.object(entry, "RESUME_PATH", None), \
                patch.object(entry, "load_instances", return_value=[self.fixtures[0][0]]), \
                patch.object(entry, "BusinessPPOTrainer", return_value=first), \
                patch("builtins.print") as printer:
            entry.main()
        output = "\n".join(str(call.args[0]) for call in printer.call_args_list)
        for label in ("阶段一训练耗时", "阶段二训练耗时", "本次训练调用总耗时"):
            self.assertIn(label, output)


if __name__ == "__main__":
    unittest.main()
