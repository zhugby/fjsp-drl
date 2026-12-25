"""两轮结果目录对比测试，只构造结果文件，不加载模型或进行训练。"""
import csv
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from b_fjsp.learning.result_comparison import compare_result_directories, read_latest_results


class ResultComparisonTests(unittest.TestCase):
    """覆盖最后评估点、固定配对、失败空值和口径差异。"""

    def row(self, **changes):
        """生成一个与现有 evaluations.csv 字段兼容的最小评估行。"""
        return dict(seed="0", stage="stage2", instance_id="case", method="ppo_sample",
                    budget_class="multi", update="2", samples="256", complete="True",
                    independent_valid="True", f1="0.2", f2="100", elapsed_seconds="2",
                    evaluation_seed="2026", trajectory_budget="4", trials="4", valid_trials="3",
                    trajectory_success_rate="0.75", f1_limit="0.3", source="ppo_sample",
                    episode_status="COMPLETED") | changes

    def write(self, directory, rows, *, status="completed"):
        """写入可独立读取的结果目录，伪模型文件用于确认比较器无需读取它。"""
        directory = Path(directory)
        directory.mkdir(parents=True)
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (directory/"evaluations.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        (directory/"run_status.json").write_text(json.dumps(dict(status=status)))
        (directory/"run_config.json").write_text(json.dumps(dict(input_signatures={"case": "same"})))
        (directory/"model.pt").write_bytes(b"not a model; must never be loaded")

    def read_diff(self, output):
        """读取对比器输出的精确 CSV，便于断言 Decimal 差值。"""
        with (output/"differences.csv").open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_latest_point_and_exact_decimal_differences(self):
        """每个身份选最后评估点，较早的更优结果不冒充最终结果。"""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.write(root/"old", [self.row(update="1", f2="1"), self.row()])
            self.write(root/"new", [self.row(f2="80.123456789123456789", elapsed_seconds="1")])
            before = (root/"old"/"evaluations.csv").read_bytes()
            output = compare_result_directories(root/"old", root/"new")
            row = self.read_diff(output)[0]
            self.assertEqual(Decimal(row["f2_delta"]), Decimal("-19.876543210876543211"))
            self.assertEqual(Decimal(row["elapsed_seconds_improvement_pct"]), 50)
            self.assertEqual(row["change"], "目标改善")
            self.assertEqual(before, (root/"old"/"evaluations.csv").read_bytes())
            self.assertEqual({p.name for p in output.iterdir()}, {"report.md", "differences.csv"})

    def test_zero_target_has_no_percentage_and_failed_target_stays_blank(self):
        """零目标只比较绝对差值，失败行不填零或参与目标均值。"""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.write(root/"old", [self.row(f1="0"), self.row(instance_id="failed", complete="False",
                       independent_valid="False", f1="", f2="", episode_status="OBJECTIVE_LIMIT_EXCEEDED")])
            self.write(root/"new", [self.row(f1="0"), self.row(instance_id="failed", complete="False",
                       independent_valid="False", f1="", f2="", episode_status="F1_TARGET_EXHAUSTED")])
            output = compare_result_directories(root/"old", root/"new")
            rows = {r["instance_id"]: r for r in self.read_diff(output)}
            self.assertEqual(rows["case"]["f1_improvement_pct"], "")
            self.assertEqual(rows["failed"]["f2_delta"], "")
            self.assertEqual(rows["failed"]["change"], "均失败")
            self.assertEqual(rows["failed"]["new_episode_status"], "F1_TARGET_EXHAUSTED")
            self.assertIn("双成功", (output/"report.md").read_text())

    def test_added_missing_and_success_transition_are_separate(self):
        """新增缺失不能混入同一配对均值，成功与失败之间的变化单独标注。"""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.write(root/"old", [self.row(), self.row(instance_id="removed"),
                       self.row(instance_id="recover", complete="False", independent_valid="False", f1="", f2="")])
            self.write(root/"new", [self.row(complete="False", independent_valid="False", f1="", f2=""),
                                   self.row(instance_id="added"), self.row(instance_id="recover")])
            output = compare_result_directories(root/"old", root/"new")
            rows = {r["instance_id"]: r for r in self.read_diff(output)}
            self.assertEqual(rows["case"]["change"], "成功转失败")
            self.assertEqual(rows["recover"]["change"], "恢复成功")
            self.assertEqual(rows["removed"]["change"], "缺失")
            self.assertEqual(rows["added"]["change"], "新增")

    def test_multiple_seed_directories_and_budget_differences(self):
        """总目录按种子配对；预算和上限差异显式列出，数值格式差异不误报。"""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in ("0", "1"):
                self.write(root/"old"/f"seed_{seed}", [self.row(seed=seed)])
                self.write(root/"new"/f"seed_{seed}", [self.row(seed=seed, trajectory_budget="8",
                             f1_limit="0.30", evaluation_seed="2027", update="3")])
            output = compare_result_directories(root/"old", root/"new")
            rows = self.read_diff(output)
            self.assertEqual(len(rows), 2)
            self.assertIn("trajectory_budget不同", rows[0]["comparison_notes"])
            self.assertNotIn("f1_limit不同", rows[0]["comparison_notes"])
            self.assertIn("evaluation_seed不同", rows[0]["comparison_notes"])

    def test_duplicate_invalid_and_running_results_are_rejected(self):
        """运行中、重复身份、非法数值与缺失成功目标均明确拒绝。"""
        cases = [([self.row(), self.row()], "completed"),
                 ([self.row(f2="NaN")], "completed"),
                 ([self.row(f2="")], "completed"),
                 ([self.row()], "running")]
        for rows, status in cases:
            with TemporaryDirectory() as folder:
                self.write(Path(folder)/"run", rows, status=status)
                with self.assertRaises(ValueError):
                    read_latest_results(Path(folder)/"run")

    def test_source_and_method_identity_are_preserved(self):
        """组合方案来源变化不会被误认成独立策略提升，不同方法不交叉配对。"""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.write(root/"old", [self.row(method="final_combined", budget_class="composite", source="retained_baseline")])
            self.write(root/"new", [self.row(method="final_combined", budget_class="composite", source="ready_sinter_postprocess"),
                                   self.row(method="ready_sinter", budget_class="postprocess")])
            output = compare_result_directories(root/"old", root/"new")
            rows = {r["method"]: r for r in self.read_diff(output)}
            self.assertEqual(rows["final_combined"]["new_source"], "ready_sinter_postprocess")
            self.assertEqual(rows["ready_sinter"]["change"], "新增")

    def test_raw_trials_reveal_failure_reasons_hidden_by_summary(self):
        """汇总同为搜索失败时，报告仍展示目标超限与目标候选耗尽的区别。"""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, reason in (("old", "OBJECTIVE_LIMIT_EXCEEDED"), ("new", "F1_TARGET_EXHAUSTED")):
                self.write(root/name, [self.row(complete="False", independent_valid="False", f1="", f2="",
                                               episode_status="NO_COMPLETE_SOLUTION")])
                trial = self.row(episode_status=reason)
                with (root/name/"evaluation_trials.csv").open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=trial)
                    writer.writeheader()
                    writer.writerows([trial]*4)
            output = compare_result_directories(root/"old", root/"new")
            row = self.read_diff(output)[0]
            self.assertEqual(json.loads(row["new_trial_status_counts"]), {"F1_TARGET_EXHAUSTED": 4})
            report = (output/"report.md").read_text()
            self.assertIn("OBJECTIVE_LIMIT_EXCEEDED", report)
            self.assertIn("F1_TARGET_EXHAUSTED", report)


if __name__ == "__main__":
    unittest.main()
