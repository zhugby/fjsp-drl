"""候选去重、预算、掩码与多步闭环测试，原始 demo 文件保持只读。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from threading import Event
from types import MappingProxyType
import unittest
from unittest.mock import patch

from b_fjsp import load_instance
from b_fjsp.actions import BatchAction, BatchMember, JointAction, RegularAction, SprayAfterWipAction
from b_fjsp.candidate_generator import generate_candidates
from b_fjsp.candidates import CandidateConfig, action_identity
from b_fjsp.decoder import preview
from b_fjsp.models import CalendarWindow
from b_fjsp.schedule import DecodeFailure
from b_fjsp.state import commit, create_initial_state
from validate_b_fjsp_candidates import run_case

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp" / "train"


class CandidateTests(unittest.TestCase):
    """各项测试分别固定一个候选覆盖、预算或状态一致性预期。"""
    def initial(self, name="01_regular"):
        """加载案例并创建独立状态，确保测试之间互不污染。"""
        instance = load_instance(ROOT / name / "instance.json")
        return instance, create_initial_state(instance)

    def limited_joint_instance(self, all_fail=False):
        """缩短首个喷雾候选日历，使初始候选失败并暴露预算扩展分支。"""
        instance, _ = self.initial("03_zero_wait_calendar")
        calendars = dict(instance.calendars_by_machine)
        calendars["S1"] = (CalendarWindow("S1", Decimal(0), Decimal(1750)),)
        if all_fail:
            calendars["S2"] = (CalendarWindow("S2", Decimal(0), Decimal(1750)),)
        instance = replace(instance, calendars_by_machine=MappingProxyType(calendars))
        return instance, create_initial_state(instance)

    def test_regular_machine_alternatives_and_future_ready(self):
        """候选应保留同工序的两个设备，晚齐套工序也能预订未来。"""
        instance, state = self.initial()
        batch = generate_candidates(instance, state)
        actions = {c.action for c in batch.candidates}
        self.assertIn(RegularAction("J01-Z0551", "P1"), actions)
        self.assertIn(RegularAction("J01-Z0551", "P2"), actions)
        self.assertTrue(any(t.occupation_start_min >= 90 for c in batch.candidates
                            if c.action == RegularAction("J01-Z0551", "P2") for t in c.plan.tasks))

    def test_joint_cartesian_options(self):
        """三路线综合案例的每个初始工单应保留四种设备组合。"""
        instance, state = self.initial("07_mixed_routes")
        batch = generate_candidates(instance, state, CandidateConfig(initial_candidates=128))
        actions = [c.action for c in batch.candidates if isinstance(c.action, JointAction)]
        self.assertEqual(len(actions), 36)
        self.assertEqual(len([a for a in actions if a.job_id == "J01"]), 4)

    def test_wip_mask_distinguishes_fixed_anchor(self):
        """案例 06 的 S1 无法满足固定锚点，S2 可行。"""
        instance, state = self.initial("06_in_progress")
        batch = generate_candidates(instance, state)
        selected = {c.action.machine_id: (c, mask)
                    for c, mask in zip(batch.candidates, batch.mask)
                    if isinstance(c.action, SprayAfterWipAction)}
        self.assertFalse(selected["S1"][1])
        self.assertEqual(selected["S1"][0].issue.code, "fixed_zero_wait_anchor_unreachable")
        self.assertTrue(selected["S2"][1])

    def test_expected_mix_and_capacity(self):
        """构造参考所需 A400+B200，并确保所有批次正量且不超容量。"""
        instance, state = self.initial("04_mixing_split_merge")
        batch = generate_candidates(instance, state)
        target = BatchAction("G1", (BatchMember("J01-Z0706", 400), BatchMember("J02-Z0706", 200)))
        self.assertIn(target, [c.action for c in batch.candidates])
        for candidate in batch.candidates:
            action = candidate.action
            self.assertTrue(all(m.qty_units > 0 for m in action.members))
            self.assertLessEqual(sum(m.qty_units for m in action.members),
                                 instance.machines_by_id[action.machine_id].batch_capacity_units)

    def test_batch_identity_normalizes_order(self):
        """不同成员排列映射到相同 ID，数量变化则产生不同 ID。"""
        first = BatchAction("G1", (BatchMember("A", 4), BatchMember("B", 2)))
        reordered = replace(first, members=tuple(reversed(first.members)))
        changed = replace(first, members=(BatchMember("A", 3), BatchMember("B", 2)))
        self.assertEqual(action_identity(first), action_identity(reordered))
        self.assertNotEqual(action_identity(first), action_identity(changed))

    def test_candidate_dedup_and_determinism(self):
        """不同填充规则的重复批次应去重，同状态重复生成完整结果一致。"""
        instance, state = self.initial("04_mixing_split_merge")
        first = generate_candidates(instance, state)
        second = generate_candidates(instance, state)
        self.assertEqual(first, second)
        self.assertEqual(len(first.candidates), len({c.candidate_id for c in first.candidates}))
        self.assertGreater(first.stats["duplicates_removed"], 0)

    def test_generation_has_no_side_effect_and_metadata_is_read_only(self):
        """生成和试排不消耗正式数量，覆盖统计不允许外部改写。"""
        instance, state = self.initial("04_mixing_split_merge")
        before, version = state.snapshot(), state.version
        batch = generate_candidates(instance, state)
        self.assertEqual(before, state.snapshot())
        self.assertEqual(version, state.version)
        with self.assertRaises(TypeError):
            batch.stats["candidates"] = 999
        with self.assertRaises(TypeError):
            batch.stats["by_type"]["batch"]["proposed"] = 999

    def test_mask_matches_preview_for_all_demos(self):
        """每个候选掩码必须与同版本单独试排的状态和计划一致。"""
        for path in sorted(ROOT.glob("*/instance.json")):
            instance = load_instance(path)
            state = create_initial_state(instance)
            batch = generate_candidates(instance, state)
            self.assertEqual(len(batch.candidates), len(batch.mask))
            for candidate, allowed in zip(batch.candidates, batch.mask):
                result = preview(instance, state, candidate.action)
                self.assertEqual(allowed, result.status == "FEASIBLE" and result.plan is not None)
                self.assertEqual(candidate.plan, result.plan)
                self.assertEqual(candidate.status, result.status)

    def test_hard_total_budget_counts_previews(self):
        """总硬预算同时限制返回候选和实际 preview 调用次数。"""
        instance, state = self.initial("07_mixed_routes")
        config = CandidateConfig(max_candidates=3, initial_candidates=3)
        with patch("b_fjsp.candidate_generator.preview", wraps=preview) as called:
            batch = generate_candidates(instance, state, config)
        self.assertEqual(len(batch.candidates), 3)
        self.assertEqual(called.call_count, 3)
        self.assertTrue(batch.coverage["budget_truncated"])

    def test_small_budget_rotates_operations(self):
        """两个名额应先覆盖两个工序，避免首个工序的设备选项占满预算。"""
        instance, state = self.initial()
        batch = generate_candidates(instance, state, CandidateConfig(max_candidates=2, initial_candidates=2))
        self.assertEqual({c.action.operation_id for c in batch.candidates}, {"J01-Z0551", "J02-Z0588"})

    def test_mixed_loop_uses_all_three_action_families(self):
        """综合案例必须实际提交常规、联合和批处理三类动作。"""
        result = run_case(ROOT / "07_mixed_routes")
        kinds = {action_identity(step["action"])[0] for step in result["trace"]}
        self.assertEqual(kinds, {"regular", "joint", "batch"})

    def test_type_and_machine_budgets(self):
        """批次类型和每台设备硬预算分别生效，截断信息可追溯。"""
        instance, state = self.initial("04_mixing_split_merge")
        config = CandidateConfig(batch_budget=1, per_machine_batch_budget=2)
        batch = generate_candidates(instance, state, config)
        self.assertLessEqual(len(batch.candidates), 1)
        self.assertGreater(batch.stats["by_type"]["batch"]["budget_omitted"], 0)
        self.assertGreater(batch.stats["per_machine_candidates_omitted"], 0)

    def test_seed_and_subset_limits_report_coverage(self):
        """种子受限、跳过子集枚举都须报告，不能声称穷尽全部数量分配。"""
        instance, state = self.initial("04_mixing_split_merge")
        config = CandidateConfig(batch_seed_limit=1, subset_threshold=0)
        batch = generate_candidates(instance, state, config)
        self.assertGreater(batch.stats["seed_operations_omitted"], 0)
        self.assertGreater(batch.stats["subset_groups_skipped"], 0)
        self.assertFalse(batch.coverage["globally_exhaustive"])
        self.assertEqual(batch.coverage["batch_search"], "heuristic")

    def test_all_false_expands_within_hard_limit(self):
        """首轮仅试到失败候选时，扩展后应找到第二台可行设备。"""
        instance, state = self.limited_joint_instance()
        config = CandidateConfig(max_candidates=2, initial_candidates=1, max_expansions=1)
        batch = generate_candidates(instance, state, config)
        self.assertEqual(batch.mask, (False, True))
        self.assertEqual(batch.stats["expansions"], 1)
        self.assertEqual(batch.status, "AVAILABLE")
        commit(instance, state, batch.candidates[1].plan)

    def test_expansion_disabled_reports_search_failure(self):
        """扩展被预算关闭时应保留搜索未完成信息，且不伪造可行动作。"""
        instance, state = self.limited_joint_instance()
        config = CandidateConfig(max_candidates=2, initial_candidates=1, max_expansions=0)
        batch = generate_candidates(instance, state, config)
        self.assertEqual(batch.status, "NO_CANDIDATE_FOUND")
        self.assertFalse(any(batch.mask))
        self.assertTrue(batch.coverage["budget_truncated"])
        self.assertTrue(batch.coverage["expansion_budget_exhausted"])

    def test_all_candidates_infeasible_keeps_diagnostics(self):
        """候选池全部失败时返回原因分布，保留全局搜索的判断边界。"""
        instance, state = self.limited_joint_instance(all_fail=True)
        batch = generate_candidates(instance, state)
        self.assertEqual(batch.status, "NO_CANDIDATE_FOUND")
        self.assertEqual(batch.stats["feasible"], 0)
        self.assertTrue(batch.stats["failure_reasons"])
        self.assertFalse(batch.coverage["globally_exhaustive"])

    def test_plan_can_commit_and_old_batch_becomes_stale(self):
        """候选计划绑定原状态，成功提交后同批其他计划全部过期。"""
        instance, state = self.initial()
        batch = generate_candidates(instance, state)
        commit(instance, state, batch.candidates[0].plan)
        with self.assertRaises(DecodeFailure):
            commit(instance, state, batch.candidates[1].plan)
        fresh = generate_candidates(instance, state)
        self.assertEqual(fresh.state_version, batch.state_version + 1)

    def test_config_and_instance_errors(self):
        """错误预算和跨实例状态应在候选构造前明确报错。"""
        for kwargs in (dict(max_candidates=True), dict(initial_candidates=0),
                       dict(subset_threshold=11), dict(max_expansions=-1),
                       dict(initial_candidates=129)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CandidateConfig(**kwargs)
        instance, state = self.initial()
        other, _ = self.initial()
        with self.assertRaises(ValueError):
            generate_candidates(other, state)

    def test_multistep_closed_loop_independent_validation(self):
        """7 个案例自动选择动作直到完成，最终数量、规则和指标必须独立通过。"""
        for path in sorted(ROOT.glob("*/instance.json")):
            with self.subTest(case=path.parent.name):
                result = run_case(path.parent)
                self.assertTrue(result["report"].valid, result["report"].issues)
                self.assertTrue(result["report"].complete)
                self.assertEqual(result["last_batch"].status, "COMPLETE")
                self.assertEqual(result["last_batch"].mask, ())
                self.assertTrue(all(step["feasible_count"] > 0 for step in result["trace"]))

    def test_small_budget_loop_is_deterministic(self):
        """单候选硬预算下也能闭环，重复执行选择轨迹和最终指标一致。"""
        config = CandidateConfig(max_candidates=1, initial_candidates=1)
        first = run_case(ROOT / "07_mixed_routes", config)
        second = run_case(ROOT / "07_mixed_routes", config)
        self.assertTrue(first["report"].valid, first["report"].issues)
        self.assertEqual(first["trace"], second["trace"])
        self.assertEqual(first["report"].recomputed_metrics, second["report"].recomputed_metrics)

    def test_generation_and_commit_use_one_locked_version(self):
        """试排期间其他线程提交须等待，候选全部属于同一读取版本。"""
        instance, state = self.initial()
        plan = preview(instance, state, RegularAction("J01-Z0551", "P2")).plan
        entered, release, committing = Event(), Event(), Event()
        def held_preview(*args):
            """阻塞首次试排，为并发提交提供可控的竞争窗口。"""
            entered.set()
            if not release.wait(5):
                raise AssertionError("测试等待超时")
            return preview(*args)
        def attempt_commit():
            """记录提交线程已经启动，然后尝试取得状态锁。"""
            committing.set()
            return commit(instance, state, plan)
        with ThreadPoolExecutor(max_workers=2) as pool:
            with patch("b_fjsp.candidate_generator.preview", side_effect=held_preview):
                generated = pool.submit(generate_candidates, instance, state)
                self.assertTrue(entered.wait(5))
                submitted = pool.submit(attempt_commit)
                self.assertTrue(committing.wait(5))
                self.assertFalse(submitted.done())
                release.set()
                batch = generated.result(timeout=5)
                submitted.result(timeout=5)
        self.assertEqual(batch.state_version, 0)
        self.assertTrue(all(c.plan.state_version == 0 for c in batch.candidates if c.plan))
        self.assertEqual(state.version, 1)


if __name__ == "__main__":
    unittest.main()
