"""业务实例回归测试，每项测试固定一个规则或状态一致性预期。"""
from decimal import Decimal as D
import unittest

from b_fjsp.calendar import WorkCalendar
from b_fjsp.models import CalendarWindow
from b_fjsp.joint_decoder import joint_times
from b_fjsp.schedule import DecodeFailure


def calendar(*windows):
    """为测试构造精确 Decimal 工作窗口。"""
    return WorkCalendar(tuple(CalendarWindow("M", D(a), D(b)) for a, b in windows))


class CalendarTests(unittest.TestCase):
    """验证分段日历、边界包含关系及联合锚点计算。"""
    def test_cross_shift_and_inverse(self):
        """跨班推进与反推起点应互相对应，并保持有效作业量。"""
        cal = calendar((0, 100), (200, 300))
        self.assertEqual(cal.advance(D(90), D(30)), 220)
        self.assertEqual(cal.start_for_end(D(220), D(30), D(0)), 90)
        self.assertEqual(cal.working_duration(D(90), D(220)), 30)

    def test_close_and_open_boundary(self):
        """检查窗口右端不开放、跨班起点和零时长规则。"""
        cal = calendar((0, 100), (200, 300))
        self.assertEqual(cal.next_open(D(100)), 200)
        self.assertEqual(cal.advance(D(80), D(20)), 100)
        self.assertFalse(cal.is_open(D(100)))
        self.assertTrue(cal.is_open(D(200)))
        self.assertIsNone(cal.start_for_end(D(200), D(20), D(0)))
        self.assertEqual(cal.advance(D(100), D(0)), 100)

    def test_insufficient_calendar(self):
        """有限工作窗口不足以容纳必要加工时长时应明确失败。"""
        cal = calendar((0, 100))
        with self.assertRaises(DecodeFailure):
            cal.advance(D(0), D(101))
        with self.assertRaises(DecodeFailure):
            cal.next_open(D(100))

    def test_fractional_time(self):
        """分数分钟跨班计算须保持精确小数结果。"""
        cal = calendar((0, 1), (2, 3))
        self.assertEqual(cal.advance(D(".9"), D(".2")), D("2.1"))
        self.assertEqual(cal.start_for_end(D("2.1"), D(".2"), D(0)), D(".9"))

    def test_joint_anchor_must_be_open_on_spray(self):
        """球磨完成时刻落在喷雾停班边界时须寻找下个合法锚点。"""
        ball = calendar((0, 1000))
        spray = calendar((0, 100), (200, 1000))
        bs, ss, anchor = joint_times(ball, spray, D(0), D(0), D(100), D(0), D(0))
        self.assertEqual((bs, ss, anchor), (100, 200, 200))

    def test_joint_disjoint_reachability(self):
        """两台设备的可达锚点无交集时应明确失败。"""
        with self.assertRaises(DecodeFailure):
            joint_times(calendar((0, 100)), calendar((200, 300)),
                        D(0), D(200), D(50), D(10), D(0))

    def test_suffix_capacity_limits_open_interval_choice(self):
        """选择开放区间内锚点时须预留喷雾后续生产容量。"""
        ball = calendar((0, 100), (200, 300))
        spray = calendar((200, 300))
        bs, ss, anchor = joint_times(ball, spray, D(0), D(200), D(100), D(0), D(200),
                                     latest_anchor=D(201))
        self.assertEqual(anchor, D("200.5"))
        self.assertEqual(spray.advance(ss, D(99)), D("299.5"))
        self.assertEqual(ball.advance(bs, D(100)), anchor)

    def test_open_interval_uses_deterministic_interior(self):
        """没有最早元素的可行开区间使用固定内部点，重复计算一致。"""
        ball = calendar((0, 100), (200, 300))
        spray = calendar((200, 300))
        first = joint_times(ball, spray, D(0), D(200), D(100), D(0), D(200))
        self.assertEqual(first, joint_times(ball, spray, D(0), D(200), D(100), D(0), D(200)))
        bs, ss, anchor = first
        self.assertEqual(ball.advance(bs, D(100)), anchor)
        self.assertEqual(ss, anchor)
        self.assertTrue(D(200) < anchor < D(300))


if __name__ == "__main__":
    unittest.main()
