"""业务环境测试，完整回合使用公开接口，失败路径通过可控预算和错误注入验证。"""
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
import unittest
from unittest.mock import patch

from b_fjsp import load_instance
from b_fjsp.candidate_generator import generate_candidates
from b_fjsp.environment import BusinessSchedulingEnv, EpisodeConfig, EpisodeStateError, InvalidActionError
from b_fjsp.models import CalendarWindow, OperationInitialState
from b_fjsp.rewards import F1Baseline, RewardConfig
from b_fjsp.schedule_validator import ScheduleIssue, ScheduleValidationReport
from validate_b_fjsp_environment import earliest_release_index, run_case, run_episode

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp" / "train"
D = Decimal


class EnvironmentTests(unittest.TestCase):
    """覆盖环境状态、奖励、非法动作与各类结束状态。"""
    def instance(self, name="01_regular"):
        """读取只读 demo，所有边界场景通过替换对象构造。"""
        return load_instance(ROOT / name / "instance.json")

    def stage2_config(self, instance, limit, **kwargs):
        """为指定实例建立绑定规则及目标参数的阶段二基准。"""
        baseline = F1Baseline(instance.config.instance_id, instance.config.rule_version,
                              instance.config.objective, D(limit))
        return RewardConfig(stage="stage2", baseline=baseline, **kwargs)

    def test_all_demos_both_stages(self):
        """7 个 demo 的两个阶段均须正常终止并独立验收通过。"""
        for path in sorted(ROOT.glob("*/instance.json")):
            with self.subTest(case=path.parent.name):
                for result in run_case(path.parent):
                    self.assertTrue(result["report"].valid)
                    self.assertTrue(result["report"].complete)
                    self.assertTrue(result["info"]["terminated"])
                    self.assertFalse(result["info"]["truncated"])
                    self.assertFalse(result["info"]["bootstrap_allowed"])

    def test_reset_restores_everything(self):
        """重复 reset 恢复初始数量、设备历史、候选、版本及奖励。"""
        env = BusinessSchedulingEnv(self.instance("02_spray_setup"))
        first, initial_info = env.reset(seed=17)
        env.step(earliest_release_index(first))
        again, info = env.reset(seed=17)
        self.assertEqual(first, again)
        self.assertEqual(env.get_schedule(), ())
        self.assertEqual(info["decision_step"], 0)
        self.assertEqual(info["cumulative_reward"], 0)
        self.assertEqual(info["objectives"], initial_info["objectives"])

    def test_state_update_and_projection(self):
        """提交后版本、步数、数量和候选目标投影与实际增量同步。"""
        env = BusinessSchedulingEnv(self.instance())
        before, _ = env.reset()
        index = earliest_release_index(before)
        candidate = before.candidates[index]
        after, _, done, truncated, info = env.step(index)
        self.assertEqual(after.state_version, before.state_version + 1)
        self.assertEqual(after.decision_step, 1)
        self.assertFalse(done or truncated)
        self.assertEqual(info["delta_f1"], candidate.delta_f1)
        self.assertEqual(info["delta_f2"], candidate.delta_f2)
        self.assertEqual(sum(op.allocated_qty_units for op in after.operations), 180)
        self.assertTrue(info["bootstrap_allowed"])
        self.assertEqual(len(info["committed_task_ids"]), 1)

    def test_initial_coverage_and_unknown_readiness(self):
        """库存覆盖与本轮分配区分，未排前序的后序就绪时刻为 None。"""
        env = BusinessSchedulingEnv(self.instance())
        observation, _ = env.reset()
        ops = {o.operation_id: o for o in observation.operations}
        covered = ops["J01-Z0548"]
        self.assertEqual(covered.allocated_qty_units, 0)
        self.assertEqual(covered.initial_covered_qty_units, 200)
        self.assertIsNone(ops["J01-Z0557"].ready_min)
        self.assertFalse(ops["J01-Z0557"].predecessor_fully_allocated)
        for op in observation.operations:
            self.assertEqual(op.required_qty_units,
                             op.allocated_qty_units + op.remaining_qty_units + op.initial_covered_qty_units)

    def test_observation_schedule_and_reports_are_detached(self):
        """观察冻结，导出的任务和报告不会被用于外部改写内部状态。"""
        env = BusinessSchedulingEnv(self.instance())
        observation, _ = env.reset()
        with self.assertRaises(FrozenInstanceError):
            observation.operations[0].remaining_qty_units = 999
        self.assertFalse(hasattr(observation.candidates[0], "plan"))
        result = run_episode(env)
        result["info"]["validation_report"].valid = False
        result["info"]["final_metrics"]["f1"] = 999
        self.assertTrue(env.validate_current_schedule().valid)
        self.assertIsInstance(env.get_schedule(), tuple)

    def test_illegal_indices_have_no_effect(self):
        """错误类型、负数及越界下标均无状态和奖励副作用。"""
        env = BusinessSchedulingEnv(self.instance())
        before, _ = env.reset()
        for index in (True, -1, 999, 0.0, None):
            with self.subTest(index=index), self.assertRaises(InvalidActionError):
                env.step(index)
            self.assertEqual(env.get_schedule(), ())
            self.assertEqual(env.action_mask, before.action_mask)
        after, _, _, _, info = env.step(earliest_release_index(before))
        self.assertEqual(after.decision_step, 1)
        self.assertEqual(info["cumulative_reward"], 0)

    def test_masked_action_and_unknown_candidate(self):
        """假掩码与当前列表不存在的 ID 应拒绝，合法候选 ID 可提交。"""
        env = BusinessSchedulingEnv(self.instance("06_in_progress"))
        observation, _ = env.reset()
        masked = next(i for i, allowed in enumerate(observation.action_mask) if not allowed)
        with self.assertRaises(InvalidActionError):
            env.step(masked)
        with self.assertRaises(InvalidActionError):
            env.step_candidate("missing")
        self.assertEqual(env.get_schedule(), ())
        index = earliest_release_index(observation)
        _, _, _, _, info = env.step_candidate(observation.candidates[index].candidate_id)
        self.assertEqual(info["decision_step"], 1)

    def test_requires_reset_and_rejects_after_done(self):
        """未初始化或已结束的环境均须先 reset 再提交。"""
        env = BusinessSchedulingEnv(self.instance())
        with self.assertRaises(EpisodeStateError):
            env.step(0)
        with self.assertRaises(EpisodeStateError):
            env.get_schedule()
        run_episode(env)
        with self.assertRaises(EpisodeStateError):
            env.step(0)
        with self.assertRaises(EpisodeStateError):
            env.step_candidate("missing")

    def test_stage1_reward_counts_change_and_telescope(self):
        """喷雾换型奖励为 -0.02，完整回合累计奖励等于负 F1。"""
        instance = self.instance("03_zero_wait_calendar")
        env = BusinessSchedulingEnv(instance)
        observation, _ = env.reset()
        _, reward, _, _, info = env.step(earliest_release_index(observation))
        self.assertEqual(reward, D("-0.02"))
        self.assertEqual(info["delta_f1"], D("0.02"))
        result = run_episode(env)
        self.assertEqual(result["info"]["cumulative_reward"], -result["report"].recomputed_metrics["f1"])

    def test_stage2_weighted_reward_and_scale(self):
        """烧结两份奖励分别按分配比例计生产结束，忽略后置并使用固定缩放。"""
        instance = self.instance("05_sinter_split")
        env = BusinessSchedulingEnv(instance, reward_config=self.stage2_config(instance, "0", f2_scale=10))
        observation, _ = env.reset()
        observation, reward, _, _, info = env.step(0)
        self.assertEqual(info["delta_f2"], 750)
        self.assertEqual(reward, -75)
        self.assertEqual(observation.f1_limit, 0)
        self.assertEqual(observation.f2_scale, 10)
        _, reward, done, truncated, info = env.step(0)
        self.assertEqual(reward, -35)
        self.assertTrue(done)
        self.assertFalse(truncated)
        self.assertEqual(info["cumulative_reward"], -110)

    def test_stage2_limit_failure_and_tolerance(self):
        """第一层超限按配置惩罚并关闭 bootstrap，容差内的值仍可继续。"""
        instance = self.instance("03_zero_wait_calendar")
        # 显式关闭新防护，继续验证提交后超限检查这一道兜底。
        config = self.stage2_config(instance, "0", failure_penalty=7,
                                    f1_target_mask=False, stage2_failure_floor=False)
        env = BusinessSchedulingEnv(instance, reward_config=config)
        env.reset()
        _, reward, done, truncated, info = env.step(0)
        self.assertEqual(info["episode_status"], "OBJECTIVE_LIMIT_EXCEEDED")
        self.assertFalse(done)
        self.assertTrue(truncated)
        self.assertFalse(info["bootstrap_allowed"])
        self.assertEqual(reward, -7)
        self.assertEqual(info["decision_step"], 1)
        env = BusinessSchedulingEnv(instance, reward_config=self.stage2_config(instance, "0", f1_tolerance=".02"))
        result = run_episode(env)
        self.assertEqual(result["info"]["episode_status"], "COMPLETED")

    def test_baseline_metadata_rejected(self):
        """基准的实例、规则和权重任一不匹配都应在创建环境时拒绝。"""
        instance = self.instance()
        config = self.stage2_config(instance, "0")
        for baseline in (replace(config.baseline, instance_id="other"),
                         replace(config.baseline, rule_version="other"),
                         replace(config.baseline, objective=replace(instance.config.objective, alpha=D(1)))):
            with self.assertRaises(ValueError):
                BusinessSchedulingEnv(instance, reward_config=replace(config, baseline=baseline))

    def test_step_limit_and_partial_validation(self):
        """达到步数上限保留合法前缀和后继候选，允许 bootstrap。"""
        env = BusinessSchedulingEnv(self.instance(), episode_config=EpisodeConfig(max_steps=1))
        result = run_episode(env)
        info = result["info"]
        self.assertEqual(info["episode_status"], "STEP_LIMIT")
        self.assertTrue(info["truncated"])
        self.assertFalse(info["terminated"])
        self.assertTrue(info["bootstrap_allowed"])
        self.assertEqual(len(result["trace"]), 1)
        self.assertFalse(result["report"].valid)
        partial = env.validate_current_schedule(require_complete=False)
        self.assertTrue(partial.valid)
        self.assertFalse(partial.complete)
        self.assertTrue(info["remaining_qty_kg"])

    def test_zero_step_limit_at_reset(self):
        """零步预算在 reset 时即截断，保留有效初始观察。"""
        env = BusinessSchedulingEnv(self.instance(), episode_config=EpisodeConfig(max_steps=0))
        observation, info = env.reset()
        self.assertEqual(info["episode_status"], "STEP_LIMIT")
        self.assertTrue(info["bootstrap_allowed"])
        self.assertFalse(info["action_available"])
        self.assertTrue(any(observation.action_mask))

    def test_time_limit_before_action_does_not_commit(self):
        """策略思考超时后在 step 边界截断，所选动作不产生提交或奖励。"""
        clock = [0.0]
        with patch("b_fjsp.environment.monotonic", side_effect=lambda: clock[0]):
            env = BusinessSchedulingEnv(self.instance(), episode_config=EpisodeConfig(time_limit_seconds=1))
            observation, _ = env.reset()
            clock[0] = 2
            _, reward, done, truncated, info = env.step(earliest_release_index(observation))
        self.assertEqual(info["episode_status"], "TIME_LIMIT")
        self.assertFalse(done)
        self.assertTrue(truncated)
        self.assertTrue(info["bootstrap_allowed"])
        self.assertEqual(info["decision_step"], 0)
        self.assertEqual(env.get_schedule(), ())
        self.assertEqual(reward, 0)

    def test_time_limit_after_generation(self):
        """候选生成耗尽预算时保留已经成功提交的任务，并返回时间截断。"""
        clock = [0.0]
        with patch("b_fjsp.environment.monotonic", side_effect=lambda: clock[0]):
            env = BusinessSchedulingEnv(self.instance(), episode_config=EpisodeConfig(time_limit_seconds=1))
            observation, _ = env.reset()
            def slow_candidates(*args):
                """用可控时间代替真实等待，验证候选生成后的预算检查。"""
                batch = generate_candidates(*args)
                clock[0] = 2.0
                return batch
            with patch("b_fjsp.environment.generate_candidates", side_effect=slow_candidates):
                _, _, _, truncated, info = env.step(earliest_release_index(observation))
        self.assertTrue(truncated)
        self.assertEqual(info["episode_status"], "TIME_LIMIT")
        self.assertEqual(info["decision_step"], 1)

    def test_initial_no_candidate(self):
        """初始日历无可行任务时，reset 返回搜索失败而非可行动作。"""
        instance = self.instance("03_zero_wait_calendar")
        windows = dict(instance.calendars_by_machine)
        for mid in ("S1", "S2"):
            windows[mid] = (CalendarWindow(mid, D(0), D(1750)),)
        instance = replace(instance, calendars_by_machine=MappingProxyType(windows))
        env = BusinessSchedulingEnv(instance)
        observation, info = env.reset()
        self.assertEqual(info["episode_status"], "NO_CANDIDATE_FOUND")
        self.assertFalse(any(observation.action_mask))
        self.assertFalse(info["action_available"])
        self.assertFalse(info["bootstrap_allowed"])
        self.assertTrue(info["candidate_stats"]["failure_reasons"])
        self.assertEqual(info["cumulative_reward"], 0)

    def test_no_candidate_after_step_has_failure_penalty(self):
        """提交后候选搜索失败应结束轨迹并只应用一次失败惩罚。"""
        env = BusinessSchedulingEnv(self.instance(), reward_config=RewardConfig(failure_penalty=3))
        observation, _ = env.reset()
        def no_candidates(*args):
            """复制真实候选结构，但模拟搜索返回全假掩码。"""
            batch = generate_candidates(*args)
            return replace(batch, mask=tuple(False for _ in batch.mask), status="NO_CANDIDATE_FOUND")
        with patch("b_fjsp.environment.generate_candidates", side_effect=no_candidates):
            _, reward, _, truncated, info = env.step(earliest_release_index(observation))
        self.assertEqual(info["episode_status"], "NO_CANDIDATE_FOUND")
        self.assertEqual(reward, -3)
        self.assertTrue(truncated)
        self.assertFalse(info["bootstrap_allowed"])

    def test_validation_failure_blocks_completion_and_report_is_detached(self):
        """完整数量遇到独立验收错误应截断，报告副本不能改写内部错误。"""
        env = BusinessSchedulingEnv(self.instance("05_sinter_split"))
        env.reset()
        env.step(0)
        failed = ScheduleValidationReport(valid=False, complete=True,
                    issues=[ScheduleIssue("INJECTED_ERROR", "测试注入验收错误")])
        with patch("b_fjsp.environment.validate_schedule", return_value=failed):
            _, reward, done, truncated, info = env.step(0)
        self.assertFalse(done)
        self.assertTrue(truncated)
        self.assertEqual(info["episode_status"], "VALIDATION_FAILED")
        self.assertEqual(reward, -1)
        self.assertEqual(info["validation_report"].issues[0].code, "INJECTED_ERROR")
        info["validation_report"].issues.clear()
        self.assertTrue(failed.issues)

    def test_full_completion_wins_over_step_limit(self):
        """最后一步同时触达步数限制时，应优先报告成功完成。"""
        env = BusinessSchedulingEnv(self.instance("05_sinter_split"), episode_config=EpisodeConfig(max_steps=2))
        result = run_episode(env)
        self.assertEqual(result["info"]["episode_status"], "COMPLETED")
        self.assertFalse(result["info"]["truncated"])

    def test_reset_all_covered_reports_missing_history(self):
        """全部已覆盖但缺末道生产历史时，初始化也须独立验收并明确失败。"""
        instance = self.instance()
        initial = {op: OperationInitialState(op, "inventory_covered", D(0))
                   for op in instance.operations_by_id}
        instance = replace(instance, operation_initial_states_by_id=MappingProxyType(initial))
        env = BusinessSchedulingEnv(instance)
        _, info = env.reset()
        self.assertEqual(info["episode_status"], "VALIDATION_FAILED")
        self.assertFalse(info["action_available"])
        self.assertIn("MISSING_COMPLETION_HISTORY", [i.code for i in info["validation_report"].issues])

    def test_zero_time_limit_at_reset(self):
        """零秒预算在初始候选生成后立即截断，仍保留后继观察。"""
        env = BusinessSchedulingEnv(self.instance(), episode_config=EpisodeConfig(time_limit_seconds=0))
        observation, info = env.reset()
        self.assertEqual(info["episode_status"], "TIME_LIMIT")
        self.assertTrue(info["bootstrap_allowed"])
        self.assertFalse(info["action_available"])
        self.assertTrue(any(observation.action_mask))
        self.assertEqual(info["cumulative_reward"], 0)

    def test_candidate_projection_matches_committed_objectives(self):
        """候选预计目标增量与实际提交后的增量一致，覆盖洗塔及末道拆批。"""
        for name in ("02_spray_setup", "04_mixing_split_merge", "07_mixed_routes"):
            env = BusinessSchedulingEnv(self.instance(name))
            observation, info = env.reset()
            while info["action_available"]:
                index = earliest_release_index(observation)
                selected = observation.candidates[index]
                observation, _, _, _, info = env.step(index)
                self.assertLessEqual(abs(selected.delta_f1 - info["delta_f1"]), D("1e-8"))
                self.assertLessEqual(abs(selected.delta_f2 - info["delta_f2"]), D("1e-8"))

    def test_state_objective_drift_blocks_completion(self):
        """独立报告合法但与环境累计值矛盾时，也必须拒绝成功终止。"""
        from b_fjsp.schedule_validator import validate_schedule
        env = BusinessSchedulingEnv(self.instance("05_sinter_split"))
        env.reset()
        env.step(0)
        def drifting_report(*args):
            """保留合法约束结果，仅注入独立目标不一致以测试最终对照。"""
            report = validate_schedule(*args)
            report.recomputed_metrics["f2"] += 1
            return report
        with patch("b_fjsp.environment.validate_schedule", side_effect=drifting_report):
            _, _, done, truncated, info = env.step(0)
        self.assertFalse(done)
        self.assertTrue(truncated)
        self.assertFalse(info["validation_report"].valid)
        self.assertEqual(info["episode_status"], "VALIDATION_FAILED")
        self.assertIn("OBJECTIVE_STATE_MISMATCH", [i.code for i in info["validation_report"].issues])

    def test_invalid_config_and_seed(self):
        """奖励、回合预算及 seed 的非法类型应提前拒绝。"""
        for kwargs in (dict(stage="bad"), dict(stage="stage2"), dict(f2_scale=0),
                       dict(failure_penalty=-1), dict(f1_tolerance="NaN")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RewardConfig(**kwargs)
        for kwargs in (dict(max_steps=True), dict(max_steps=-1), dict(time_limit_seconds=float("inf"))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                EpisodeConfig(**kwargs)
        env = BusinessSchedulingEnv(self.instance())
        with self.assertRaises(ValueError):
            env.reset(seed=True)


if __name__ == "__main__":
    unittest.main()
