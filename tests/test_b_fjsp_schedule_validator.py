"""独立排程验收测试，用正确任务的定向篡改验证每类规则的拦截能力。"""
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import unittest
from unittest.mock import patch

from b_fjsp.schedule_validator import validate_schedule
from validate_b_fjsp_schedule import build_reference_schedules, validate_case

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp" / "train"
D = Decimal


def shift_task(task, offset):
    """整体平移一个任务，保留阶段时长及相对边界，用来隔离时序规则。"""
    return replace(
        task, occupation_start_min=task.occupation_start_min + offset,
        production_end_min=task.production_end_min + offset, release_min=task.release_min + offset,
        phases=tuple(replace(p, start_min=p.start_min + offset, end_min=p.end_min + offset)
                     for p in task.phases),
        members=tuple(replace(m, flow_ready_min=m.flow_ready_min + offset) for m in task.members))


class ScheduleValidatorTests(unittest.TestCase):
    """验收正确参考结果，并覆盖数量、时间、历史、指标及部分排程错误。"""
    @classmethod
    def setUpClass(cls):
        """只生成一次不可变参考任务，各测试通过复制列表与替换数据类进行篡改。"""
        cls.fixtures = {}
        for path in sorted(ROOT.glob("*/instance.json")):
            cls.fixtures[path.parent.name] = build_reference_schedules(path.parent)

    def fixture(self, name="01_regular", scenario=0):
        """返回独立的任务列表，避免一项测试对另一项测试造成污染。"""
        instance, scenarios = self.fixtures[name]
        _, tasks, expected, _ = scenarios[scenario]
        return instance, list(tasks), deepcopy(expected)

    def assert_code(self, instance, tasks, code, **kwargs):
        """要求验收失败且包含目标规则码，约束错误时指标必须标记为不可用。"""
        report = validate_schedule(instance, tasks, **kwargs)
        self.assertFalse(report.valid)
        self.assertIn(code, [i.code for i in report.issues], report.issues)
        return report

    def test_all_reference_schedules(self):
        """全部 7 个案例、10 个场景应完整通过，并与两套已有指标一致。"""
        count = sum(len(validate_case(path.parent)) for path in sorted(ROOT.glob("*/instance.json")))
        self.assertEqual(count, 10)

    def test_removed_quantity(self):
        """删除末道一批数量后，应报告实际未排量且完整 F2 留空。"""
        instance, tasks, _ = self.fixture("05_sinter_split")
        report = self.assert_code(instance, tasks[:1], "INCOMPLETE_SCHEDULE")
        self.assertEqual(report.remaining_qty_kg, {"J01-Z0557": D(100)})
        self.assertFalse(report.complete)
        self.assertIsNone(report.recomputed_metrics["f2"])

    def test_overallocation_and_unit_mismatch(self):
        """增加一份超出需求的成员与不匹配刻度均应被拦截。"""
        instance, tasks, _ = self.fixture("05_sinter_split")
        member = tasks[-1].members[0]
        tasks[-1] = replace(tasks[-1], members=(replace(member, qty_units=101, qty_kg=D(101)),))
        self.assert_code(instance, tasks, "QUANTITY_EXCEEDED")
        tasks[-1] = replace(tasks[-1], members=(replace(member, qty_kg=D(99)),))
        self.assert_code(instance, tasks, "QUANTITY_UNIT_MISMATCH")

    def test_non_candidate_device(self):
        """设备存在但没有该成员的加工选项时，应拒绝设备指派。"""
        instance, tasks, _ = self.fixture()
        tasks[0] = replace(tasks[0], machine_id="D1")
        self.assert_code(instance, tasks, "MACHINE_NOT_ELIGIBLE")

    def test_unknown_ids_and_duplicate_task(self):
        """悬空设备、悬空工序与重复任务 ID 均返回诊断。"""
        instance, tasks, _ = self.fixture()
        altered = list(tasks)
        altered[0] = replace(tasks[0], machine_id="missing")
        self.assert_code(instance, altered, "UNKNOWN_MACHINE")
        altered[0] = replace(tasks[0], members=(replace(tasks[0].members[0], operation_id="missing"),))
        self.assert_code(instance, altered, "UNKNOWN_OPERATION")
        tasks[1] = replace(tasks[1], task_id=tasks[0].task_id)
        self.assert_code(instance, tasks, "DUPLICATE_TASK_ID")

    def test_device_overlap_includes_shutdown(self):
        """停班期间任务仍占机，另一任务插入该区间应被发现。"""
        instance, tasks, _ = self.fixture("03_zero_wait_calendar", 1)
        spray = next(t for t in tasks if t.operation_code == "Z0549")
        extra = shift_task(replace(spray, task_id="inserted"), D(150))
        self.assert_code(instance, tasks + [extra], "DEVICE_OVERLAP")

    def test_initial_device_occupation(self):
        """任务整体提前到设备初始占用期间应被拒绝。"""
        instance, tasks, _ = self.fixture("06_in_progress")
        tasks[0] = shift_task(tasks[0], D(-1))
        self.assert_code(instance, tasks, "INITIAL_OCCUPATION_CONFLICT")

    def test_wrong_phase_duration_and_sequence(self):
        """声明错误生产时长、删除阶段都应被拦截。"""
        instance, tasks, _ = self.fixture()
        phases = list(tasks[0].phases)
        phases[2] = replace(phases[2], work_min=phases[2].work_min + 1)
        altered = list(tasks)
        altered[0] = replace(tasks[0], phases=tuple(phases))
        self.assert_code(instance, altered, "PHASE_WORK_MISMATCH")
        tasks[0] = replace(tasks[0], phases=tasks[0].phases[1:])
        self.assert_code(instance, tasks, "INVALID_PHASE_SEQUENCE")

    def test_artificial_wait_and_shutdown_tail(self):
        """阶段插入空等及把生产结束拖到停班尾部都应报错。"""
        instance, tasks, _ = self.fixture("05_sinter_split")
        first = tasks[0]
        phases = list(first.phases)
        phases[2] = replace(phases[2], end_min=D(1100))
        tasks[0] = replace(first, phases=tuple(phases), production_end_min=D(1100),
                           release_min=D(1100), members=(replace(first.members[0], flow_ready_min=D(1160)),))
        self.assert_code(instance, tasks, "PHASE_CALENDAR_MISMATCH")
        instance, tasks, _ = self.fixture()
        phases = list(tasks[0].phases)
        phases[2] = replace(phases[2], start_min=phases[2].start_min + 1)
        tasks[0] = replace(tasks[0], phases=tuple(phases))
        self.assert_code(instance, tasks, "PHASE_GAP")

    def test_material_and_precedence(self):
        """保持加工时长正确，仅提前任务也应检测齐套或前序流转错误。"""
        instance, tasks, _ = self.fixture()
        changed = list(tasks)
        changed[0] = shift_task(tasks[0], D(-10))
        self.assert_code(instance, changed, "MATERIAL_NOT_READY")
        tasks[-1] = shift_task(tasks[-1], D(-1))
        self.assert_code(instance, tasks, "PRECEDENCE_VIOLATION")

    def test_zero_wait_and_detection(self):
        """改变喷雾起点或球磨检测量须发现特殊工艺错误。"""
        instance, tasks, _ = self.fixture("03_zero_wait_calendar")
        index = next(i for i, t in enumerate(tasks) if t.operation_code == "Z0549")
        changed = list(tasks)
        changed[index] = shift_task(tasks[index], D(1))
        self.assert_code(instance, changed, "ZERO_WAIT_VIOLATION")
        ball = tasks[0]
        phases = list(ball.phases)
        phases[-1] = replace(phases[-1], work_min=D(1))
        tasks[0] = replace(ball, phases=tuple(phases))
        self.assert_code(instance, tasks, "PHASE_WORK_MISMATCH")

    def test_spray_history_recomputed(self):
        """洗塔不能被任务声明成换型，即使任务仍包含合法阶段类型。"""
        instance, tasks, _ = self.fixture("02_spray_setup")
        index = next(i for i, t in enumerate(tasks) if t.operation_code == "Z0549"
                     and t.phases[0].work_min == 600)
        phases = list(tasks[index].phases)
        phases[0] = replace(phases[0], work_min=D(120))
        tasks[index] = replace(tasks[index], phases=tuple(phases))
        self.assert_code(instance, tasks, "PHASE_WORK_MISMATCH")

    def test_transport_and_flow(self):
        """占机转运与不占机后置分别校验，不能用同一完成时刻替代。"""
        instance, tasks, _ = self.fixture("04_mixing_split_merge")
        phases = list(tasks[0].phases)
        phases[-1] = replace(phases[-1], work_min=D(0))
        changed = list(tasks)
        changed[0] = replace(tasks[0], phases=tuple(phases))
        self.assert_code(instance, changed, "PHASE_WORK_MISMATCH")
        members = list(tasks[0].members)
        members[0] = replace(members[0], flow_ready_min=members[0].flow_ready_min - 1)
        tasks[0] = replace(tasks[0], members=tuple(members))
        self.assert_code(instance, tasks, "FLOW_TIME_MISMATCH")

    def test_batch_capacity_and_product(self):
        """篡改后仍须重新核对锅容量与同品名，而非相信原排程已合法。"""
        instance, tasks, _ = self.fixture("04_mixing_split_merge")
        member = tasks[0].members[0]
        altered = list(tasks)
        altered[0] = replace(tasks[0], members=(replace(member, qty_units=601, qty_kg=D(601)),))
        self.assert_code(instance, altered, "BATCH_CAPACITY_EXCEEDED")
        altered = list(tasks)
        members = list(tasks[0].members)
        members[1] = replace(members[1], operation_id="J03-Z0706")
        altered[0] = replace(tasks[0], members=tuple(members))
        self.assert_code(instance, altered, "DIFFERENT_PRODUCT_NAMES")

    def test_partial_prefix_and_final_requirement(self):
        """合法前缀允许部分验收，但最终验收须指出剩余量。"""
        instance, tasks, _ = self.fixture()
        partial = validate_schedule(instance, tasks[:1], require_complete=False)
        self.assertTrue(partial.valid, partial.issues)
        self.assertFalse(partial.complete)
        self.assertIsNone(partial.recomputed_metrics["f2"])
        self.assert_code(instance, tasks[:1], "INCOMPLETE_SCHEDULE")

    def test_partial_cannot_skip_predecessor(self):
        """允许部分排程仍要求已有后序的前序全部安排。"""
        instance, tasks, _ = self.fixture()
        report = self.assert_code(instance, tasks[-1:], "PREDECESSOR_INCOMPLETE", require_complete=False)
        self.assertIsNone(report.recomputed_metrics)

    def test_empty_partial_and_wrong_container(self):
        """空前缀合法且不完整，非任务列表输入应返回结构诊断。"""
        instance, _, _ = self.fixture()
        report = validate_schedule(instance, [], require_complete=False)
        self.assertTrue(report.valid)
        self.assertFalse(report.complete)
        self.assert_code(instance, None, "INVALID_TASKS")

    def test_malformed_task_data(self):
        """无效成员、布尔数量和非有限时间应返回诊断而非算术异常。"""
        instance, tasks, _ = self.fixture()
        bad_tasks = [None, replace(tasks[0], phases=None), replace(tasks[0], members=None),
                     replace(tasks[0], release_min=D("NaN")),
                     replace(tasks[0], members=(replace(tasks[0].members[0], qty_units=True),))]
        for bad in bad_tasks:
            with self.subTest(bad=bad):
                report = validate_schedule(instance, [bad], require_complete=False)
                self.assertFalse(report.valid)
                self.assertIsNone(report.recomputed_metrics)

    def test_initial_operation_cannot_be_rescheduled(self):
        """即便工序 ID 合法，库存覆盖的工序也不能重新计入本轮任务。"""
        instance, tasks, _ = self.fixture()
        original = tasks[0]
        tasks[0] = replace(original, operation_code="Z0549", members=(
            replace(original.members[0], operation_id="J01-Z0549"),))
        self.assert_code(instance, tasks, "INITIAL_OPERATION_RESCHEDULED")

    def test_non_batch_operation_cannot_split(self):
        """常规工序即使总量守恒，也不能拆成两次设备任务。"""
        instance, tasks, _ = self.fixture()
        original = tasks[0]
        member = original.members[0]
        half = replace(member, qty_units=100, qty_kg=D(100))
        tasks[0] = replace(original, members=(half,))
        tasks.append(shift_task(replace(original, task_id="split", members=(half,)), D(100)))
        self.assert_code(instance, tasks, "NON_BATCH_SPLIT")

    def test_duplicate_member_and_task_boundary(self):
        """同一任务重复成员及任务级结束字段篡改均须定位。"""
        instance, tasks, _ = self.fixture()
        changed = list(tasks)
        changed[0] = replace(tasks[0], members=tasks[0].members * 2)
        self.assert_code(instance, changed, "DUPLICATE_MEMBER")
        tasks[0] = replace(tasks[0], production_end_min=tasks[0].production_end_min + 1)
        self.assert_code(instance, tasks, "TASK_BOUNDARY_MISMATCH")

    def test_missing_completion_history_is_explicit(self):
        """末道初始覆盖时可确认数量完整，但不能伪造加权生产完工目标。"""
        from b_fjsp.models import OperationInitialState
        from types import MappingProxyType
        instance, _, _ = self.fixture()
        initial = dict(instance.operation_initial_states_by_id)
        for op in instance.operations_by_id:
            initial[op] = OperationInitialState(op, "inventory_covered", D(0))
        instance = replace(instance, operation_initial_states_by_id=MappingProxyType(initial))
        report = self.assert_code(instance, [], "MISSING_COMPLETION_HISTORY")
        self.assertTrue(report.complete)
        self.assertIsNone(report.recomputed_metrics["f2"])

    def test_claimed_metric_errors_and_roundoff(self):
        """错误指标、缺失字段和非法换洗事件应报错，微小舍入差允许通过。"""
        instance, tasks, expected = self.fixture("02_spray_setup")
        for key in ("f1", "f2"):
            claimed = deepcopy(expected)
            claimed[key] += 1
            self.assert_code(instance, tasks, "METRIC_MISMATCH", claimed_metrics=claimed)
        claimed = deepcopy(expected)
        claimed["f2"] += D("0.000000001")
        self.assertTrue(validate_schedule(instance, tasks, claimed_metrics=claimed).valid)
        claimed = deepcopy(expected)
        claimed["wash_events"][0] = None
        self.assert_code(instance, tasks, "METRIC_MISMATCH", claimed_metrics=claimed)
        claimed = deepcopy(expected)
        claimed["wash_count"] += D("0.000000001")
        self.assert_code(instance, tasks, "METRIC_MISMATCH", claimed_metrics=claimed)
        del expected["f1"]
        self.assert_code(instance, tasks, "METRIC_MISMATCH", claimed_metrics=expected)

    def test_independent_of_decoder_and_input_order(self):
        """打乱最终任务顺序并禁止解码器调用，独立校验仍应正确且不修改输入。"""
        instance, tasks, expected = self.fixture("07_mixed_routes")
        tasks.reverse()
        before = list(tasks)
        with patch("b_fjsp.decoder.preview", side_effect=AssertionError("禁止调用解码器")), patch(
                "b_fjsp.state.metrics", side_effect=AssertionError("禁止读取状态指标")):
            report = validate_schedule(instance, tasks, claimed_metrics=expected)
        self.assertTrue(report.valid, report.issues)
        self.assertEqual(before, tasks)


if __name__ == "__main__":
    unittest.main()
