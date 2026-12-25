"""业务实例回归测试，每项测试固定一个规则或状态一致性预期。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
import unittest

from b_fjsp import load_instance
from b_fjsp.actions import BatchAction, BatchMember, JointAction, RegularAction
from b_fjsp.decoder import preview
from b_fjsp.models import CalendarWindow
from b_fjsp.replay import replay_case
from b_fjsp.schedule import DecodeFailure
from b_fjsp.state import commit, create_initial_state, metrics

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp" / "train"


class DecoderTests(unittest.TestCase):
    """验证参考回放、错误动作以及试排与提交的一致性。"""
    def instance(self, name="01_regular"):
        """加载指定 demo，默认使用常规工序案例。"""
        return load_instance(ROOT / name / "instance.json")

    def test_all_reference_schedules_and_checks(self):
        """回放全部 10 份参考排程及其独立试排检查。"""
        count = sum(len(replay_case(path.parent)) for path in sorted(ROOT.glob("*/instance.json")))
        self.assertEqual(count, 10)

    def test_preview_is_pure_repeatable_and_snapshot_is_detached(self):
        """重复试排一致，原状态和只读计划不受调用方改写影响。"""
        instance = self.instance()
        state = create_initial_state(instance)
        before = state.snapshot()
        action = RegularAction("J01-Z0551", "P2")
        first = preview(instance, state, action)
        self.assertEqual(first.plan, preview(instance, state, action).plan)
        self.assertEqual(before, state.snapshot())
        before["remaining"].clear()
        self.assertTrue(state.snapshot()["remaining"])
        with self.assertRaises(TypeError):
            first.plan.expected["tasks"] = ()

    def test_stale_and_repeated_commit_leave_state_untouched(self):
        """过期计划与重复提交须被拒绝，且不得留下部分变更。"""
        instance = self.instance()
        state = create_initial_state(instance)
        one = preview(instance, state, RegularAction("J01-Z0551", "P2")).plan
        two = preview(instance, state, RegularAction("J02-Z0588", "D1")).plan
        commit(instance, state, one)
        before = state.snapshot()
        for plan in (one, two):
            with self.assertRaises(DecodeFailure):
                commit(instance, state, plan)
            self.assertEqual(before, state.snapshot())

    def test_forged_plan_and_foreign_state(self):
        """拒绝被修改的计划和属于其他状态身份的计划。"""
        instance = self.instance()
        state = create_initial_state(instance)
        plan = preview(instance, state, RegularAction("J01-Z0551", "P2")).plan
        forged = replace(plan, tasks=(replace(plan.tasks[0], release_min=Decimal(0)),))
        with self.assertRaises(DecodeFailure):
            commit(instance, state, forged)
        with self.assertRaises(DecodeFailure):
            commit(instance, state.clone(), plan)
        self.assertEqual(state.version, 0)

    def test_joint_calendar_failure_is_atomic(self):
        """联合排时失败时，两台设备及工序数量均保持原值。"""
        instance = self.instance("03_zero_wait_calendar")
        calendars = dict(instance.calendars_by_machine)
        calendars["S1"] = (CalendarWindow("S1", Decimal(0), Decimal(1900)),)
        instance = replace(instance, calendars_by_machine=MappingProxyType(calendars))
        state = create_initial_state(instance)
        before = state.snapshot()
        result = preview(instance, state, JointAction("J01", "B1", "S1"))
        self.assertEqual(result.status, "NO_FEASIBLE_WINDOW")
        self.assertEqual(before, state.snapshot())
        self.assertEqual(state.version, 0)

    def test_batch_quantity_errors(self):
        """拒绝空批次、非法刻度、超量和重复成员等错误动作。"""
        instance = self.instance("04_mixing_split_merge")
        state = create_initial_state(instance)
        cases = [
            ((), "invalid_members"),
            ((BatchMember("J01-Z0706", 0),), "invalid_quantity"),
            ((BatchMember("J01-Z0706", True),), "invalid_quantity"),
            ((BatchMember("J01-Z0706", 401),), "quantity_exceeds_remaining"),
            ((BatchMember("J01-Z0706", 100), BatchMember("J01-Z0706", 100)), "duplicate_member"),
            ((BatchMember([], 1),), "invalid_id"),
        ]
        for members, code in cases:
            with self.subTest(code=code):
                before = state.snapshot()
                result = preview(instance, state, BatchAction("G1", members))
                self.assertEqual(result.issue.code, code)
                self.assertEqual(before, state.snapshot())

    def test_wrong_and_unknown_actions(self):
        """错误动作类型、非法 ID 和设备不匹配应返回对应诊断。"""
        instance = self.instance()
        state = create_initial_state(instance)
        actions = [
            (object(), "unknown_action_type"),
            (RegularAction([], "P1"), "invalid_id"),
            (RegularAction("missing", "P1"), "unknown_operation"),
            (RegularAction("J01-Z0551", "missing"), "unknown_machine"),
            (RegularAction("J01-Z0551", "D1"), "machine_not_eligible"),
            (RegularAction("J01-Z0557", "F1"), "wrong_action_type"),
        ]
        for action, code in actions:
            self.assertEqual(preview(instance, state, action).issue.code, code)

    def test_concurrent_commit_only_one_succeeds(self):
        """同一版本的计划并发提交时只允许一次成功。"""
        instance = self.instance()
        state = create_initial_state(instance)
        plan = preview(instance, state, RegularAction("J01-Z0551", "P2")).plan
        def attempt():
            """模拟竞争提交，把版本冲突转换为测试可统计的失败结果。"""
            try:
                commit(instance, state, plan)
                return True
            except DecodeFailure:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(lambda _: attempt(), range(2))), 1)
        self.assertEqual(state.version, 1)
        self.assertEqual(len(state.snapshot()["tasks"]), 1)

    def test_phase_endpoints_and_completed_operation(self):
        """核对烧结跨班边界、加权完工及排完后重复分配的拒绝行为。"""
        instance = self.instance("05_sinter_split")
        state = create_initial_state(instance)
        for units in (300, 100):
            result = preview(instance, state, BatchAction("F1", (BatchMember("J01-Z0557", units),)))
            commit(instance, state, result.plan)
        tasks = state.snapshot()["tasks"]
        self.assertEqual(tasks[0].release_min, 1000)
        self.assertEqual(tasks[1].occupation_start_min, 1100)
        self.assertEqual(metrics(instance, state)["f2"], 1100)
        self.assertEqual(preview(instance, state, BatchAction("F1", (
            BatchMember("J01-Z0557", 1),))).issue.code, "operation_fully_allocated")


if __name__ == "__main__":
    unittest.main()
