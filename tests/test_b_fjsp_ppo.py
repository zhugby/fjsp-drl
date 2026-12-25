"""PPO、GAE、两阶段边界、checkpoint 和完整训练链路测试。"""
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from b_fjsp import (CandidateConfig, EpisodeConfig, F1Baseline, RewardConfig, load_instance)
from b_fjsp.encoding import EncoderConfig, FeatureSchema
from b_fjsp.environment import BusinessSchedulingEnv
from b_fjsp.learning import (BusinessActorCritic, BusinessPPOTrainer, PPOConfig, PPOUpdater,
                             RolloutCollector, compute_gae)
from b_fjsp.learning.ppo import clipped_loss
from validate_b_fjsp_ppo import smoke_training

# 阶段二业务防护测试集中在此文件，避免增加单独运行入口。
from b_fjsp import InvalidActionError, generate_candidates
from b_fjsp.actions import JointAction
from b_fjsp.decoder import preview
from b_fjsp.encoding import build_encoding_input, build_graph_template
from b_fjsp.learning.checkpoint import reward_from_dict, reward_to_dict
from b_fjsp.learning.trainer import ScheduleSolution
from b_fjsp.rewards import ObjectiveValues, calculate_reward, resolve_reward_config, stage2_cost_bound
from b_fjsp.schedule_validator import validate_schedule
from b_fjsp.sintering_baseline import ready_priority_sintering
from b_fjsp.state import create_initial_state
from validate_b_fjsp_schedule import build_reference_schedules

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp" / "train"

D = Decimal


class PPOTests(unittest.TestCase):
    """手算测试固定数值，集成测试使用真实业务环境与独立验收。"""
    @classmethod
    def setUpClass(cls):
        """保存只读实例供测试构建各类环境。"""
        cls.instances = [load_instance(p) for p in sorted(ROOT.glob("*/instance.json"))]
        cls.schema = FeatureSchema.fit(cls.instances)

    def policy(self):
        """固定种子的小模型用于快速更新与保存恢复测试。"""
        torch.manual_seed(7)
        return BusinessActorCritic(self.schema, EncoderConfig(hidden_dim=16, category_dim=4))

    def collector(self, policy=None, instance=None, reward=None, episode=None, **kwargs):
        """建立单实例采样器，测试之间不共享部分回合。"""
        instance = instance or self.instances[0]
        policy = policy or self.policy()
        return RolloutCollector(policy, [instance], {instance.config.instance_id: reward or RewardConfig()},
                                CandidateConfig(), episode or EpisodeConfig(), **kwargs)

    def test_gae_hand_calculation(self):
        """两个相邻转移的 lambda=1 优势为 [5,1]，价值目标为 [6,4]。"""
        base = self.collector().collect(1, policy_version=0).transitions[0]
        first = replace(base, old_value=1, reward=2, next_value=3, episode_id=1)
        last = replace(base, old_value=3, reward=4, next_value=0, episode_id=1,
                       terminated=True, truncated=False, bootstrap_allowed=False)
        result = compute_gae([first, last], gamma=1, gae_lambda=1)
        torch.testing.assert_close(result.advantages, torch.tensor([5.0, 1.0]))
        torch.testing.assert_close(result.value_targets, torch.tensor([6.0, 4.0]))

    def test_truncation_bootstraps_but_does_not_cross_reset(self):
        """时间截断补后继价值，但下一回合的大额奖励不泄漏到前一回合。"""
        base = self.collector().collect(1, policy_version=0).transitions[0]
        first = replace(base, old_value=1, reward=2, next_value=5, episode_id=1, truncated=True)
        second = replace(base, old_value=0, reward=100, next_value=0, episode_id=2,
                         terminated=True, bootstrap_allowed=False)
        result = compute_gae([first, second], gamma=1, gae_lambda=1)
        torch.testing.assert_close(result.advantages, torch.tensor([6.0, 100.0]))
        torch.testing.assert_close(result.value_targets, torch.tensor([7.0, 100.0]))

    def test_failure_and_rollout_horizon(self):
        """失败轨迹后继价值为零；普通 rollout 尾部仍补一次后继价值。"""
        base = self.collector().collect(1, policy_version=0).transitions[0]
        failed = replace(base, reward=-1, old_value=1, next_value=0, truncated=True, bootstrap_allowed=False)
        self.assertEqual(compute_gae([failed]).advantages.item(), -2)
        running = replace(base, reward=2, old_value=1, next_value=5)
        self.assertEqual(compute_gae([running], gamma=1).advantages.item(), 6)

    def test_mixed_stage_and_bad_terminal_rejected(self):
        """优势不跨阶段计算，真实终止不能保留 bootstrap。"""
        base = self.collector().collect(1, policy_version=0).transitions[0]
        with self.assertRaises(ValueError):
            compute_gae([base, replace(base, stage="stage2")])
        with self.assertRaises(ValueError):
            replace(base, terminated=True, bootstrap_allowed=True)
        with self.assertRaises(ValueError):
            replace(base, reward=float("nan"))

    def test_old_phase_rollout_cannot_update_new_phase(self):
        """即使策略版本编号相同，阶段一轨迹也不能进入阶段二更新器。"""
        policy = self.policy()
        rollout = self.collector(policy=policy).collect(1, policy_version=0)
        updater = PPOUpdater(policy, PPOConfig(epochs=1), stage="stage2")
        with self.assertRaises(ValueError):
            updater.update(rollout)
        self.assertEqual(updater.update_count, 0)

    def test_collector_snapshots_and_no_graph(self):
        """保存 CPU 特征副本及常数旧统计，修改样本不影响环境及其他样本。"""
        collector = self.collector()
        rollout = collector.collect(2, policy_version=0)
        first, second = rollout.transitions
        self.assertEqual(first.encoded_input.graph.operation_numeric.device.type, "cpu")
        self.assertFalse(first.encoded_input.graph.operation_numeric.requires_grad)
        first.encoded_input.graph.operation_numeric.fill_(999)
        self.assertFalse((second.encoded_input.graph.operation_numeric == 999).all())
        self.assertFalse((collector._encode().graph.operation_numeric == 999).all())

    def test_rollout_continues_same_episode_across_updates(self):
        """采样长度截断保留运行环境，下一批继续同一回合与状态版本。"""
        collector = self.collector(instance=self.instances[-1])
        first = collector.collect(1, policy_version=0)
        second = collector.collect(1, policy_version=0)
        self.assertEqual(first.transitions[0].episode_id, second.transitions[0].episode_id)
        self.assertEqual(second.transitions[0].encoded_input.graph.metadata[0].state_version, 1)

    def test_collector_true_terminal_and_step_truncation(self):
        """正常完成的后继价值为零，步数截断使用最终观察估值。"""
        normal = self.collector(instance=self.instances[4]).collect(2, policy_version=0)
        self.assertTrue(normal.transitions[-1].terminated)
        self.assertEqual(normal.transitions[-1].next_value, 0)
        truncated = self.collector(episode=EpisodeConfig(max_steps=1)).collect(1, policy_version=0)
        transition = truncated.transitions[0]
        self.assertTrue(transition.truncated)
        self.assertTrue(transition.bootstrap_allowed)
        self.assertEqual(truncated.episodes[0]["status"], "STEP_LIMIT")

    def test_two_stage_reward_collection(self):
        """阶段一累计等于负 F1，阶段二按份额累计等于缩放后的负 F2。"""
        first = self.collector(instance=self.instances[2]).collect(3, policy_version=0)
        self.assertAlmostEqual(sum(t.reward for t in first.transitions),
                               -float(first.episodes[0]["metrics"]["f1"]), places=7)
        instance = self.instances[4]
        baseline = F1Baseline(instance.config.instance_id, instance.config.rule_version,
                              instance.config.objective, Decimal(0))
        reward = RewardConfig(stage="stage2", baseline=baseline, f2_scale=10)
        second = self.collector(instance=instance, reward=reward).collect(2, policy_version=0)
        self.assertAlmostEqual(sum(t.reward for t in second.transitions), -110)
        self.assertTrue(all(t.stage == "stage2" for t in second.transitions))

    def test_objective_failure_has_no_bootstrap(self):
        """第一层超限奖励包含配置惩罚，截断轨迹关闭后继价值。"""
        instance = self.instances[2]
        reward = RewardConfig(stage="stage2", baseline=F1Baseline(
            instance.config.instance_id, instance.config.rule_version, instance.config.objective, Decimal(0)),
            failure_penalty=7, f1_target_mask=False, stage2_failure_floor=False)
        rollout = self.collector(instance=instance, reward=reward).collect(1, policy_version=0)
        self.assertEqual(rollout.transitions[0].reward, -7)
        self.assertTrue(rollout.transitions[0].truncated)
        self.assertFalse(rollout.transitions[0].bootstrap_allowed)
        self.assertEqual(rollout.transitions[0].next_value, 0)

    def test_empty_initializations_are_bounded(self):
        """全实例初始化无动作时有明确重试上限，不能无限采样空回合。"""
        collector = self.collector(episode=EpisodeConfig(max_steps=0), max_empty_episodes=2)
        with self.assertRaises(RuntimeError):
            collector.collect(1, policy_version=0)
        self.assertEqual(collector.cursor, 2)

    def test_uncommitted_timeout_not_recorded(self):
        """策略计算期间耗时超限不制造动作样本，持续发生时明确停止。"""
        clock = [0.0]
        collector = self.collector(episode=EpisodeConfig(time_limit_seconds=1), max_empty_episodes=2)
        original = collector.policy.act
        def slow_act(*args, **kwargs):
            """在真实动作计算后推进测试时钟，触发提交前超时。"""
            result = original(*args, **kwargs)
            clock[0] += 2
            return result
        with patch("b_fjsp.environment.monotonic", side_effect=lambda: clock[0]), patch.object(
                collector.policy, "act", side_effect=slow_act):
            with self.assertRaises(RuntimeError):
                collector.collect(1, policy_version=0)

    def test_clipped_loss_hand_calculation(self):
        """概率比 [1.5,.5] 与优势 [2,-2] 的裁剪策略损失为 -0.4。"""
        config = PPOConfig(clip_epsilon=.2, value_coef=.5, entropy_coef=.01)
        terms = clipped_loss(torch.tensor([1.5, .5]).log(), torch.zeros(2),
                             torch.tensor([2.0, -2.0]), torch.tensor([1.0, 3.0]),
                             torch.tensor([2.0, 1.0]), torch.tensor([.2, .4]), config)
        self.assertAlmostEqual(terms.policy.item(), -.4, places=6)
        self.assertAlmostEqual(terms.value.item(), 1.25, places=6)
        self.assertAlmostEqual(terms.entropy.item(), .3, places=6)
        self.assertAlmostEqual(terms.total.item(), -.4 + .5 * 1.25 - .01 * .3, places=6)
        self.assertEqual(terms.clip_fraction.item(), 1)

    def test_update_changes_parameters_and_rejects_stale_rollout(self):
        """一次更新产生有限日志并更新参数，旧版本轨迹再次使用应拒绝。"""
        policy = self.policy()
        updater = PPOUpdater(policy, PPOConfig(epochs=2, minibatch_size=4))
        rollout = self.collector(policy=policy).collect(8, policy_version=0)
        before = {k: v.clone() for k, v in policy.state_dict().items()}
        log = updater.update(rollout)
        self.assertEqual(log["update"], 1)
        self.assertTrue(any(not torch.equal(v, before[k]) for k, v in policy.state_dict().items()))
        self.assertTrue(all(torch.isfinite(torch.tensor(log[k])) for k in
                            ("policy_loss", "value_loss", "entropy", "approx_kl", "grad_norm")))
        with self.assertRaises(ValueError):
            updater.update(rollout)

    def test_one_sample_advantage_normalization_is_finite(self):
        """单样本标准化使用总体标准差，避免无偏标准差产生 NaN。"""
        policy = self.policy()
        updater = PPOUpdater(policy, PPOConfig(epochs=1, minibatch_size=1))
        rollout = self.collector(policy=policy).collect(1, policy_version=0)
        self.assertTrue(torch.isfinite(torch.tensor(updater.update(rollout)["value_loss"])))

    def test_nonfinite_update_rolls_back_all_minibatches(self):
        """第二个 minibatch 出错时恢复第一个 minibatch 已改写的参数和 Adam。"""
        policy = self.policy()
        updater = PPOUpdater(policy, PPOConfig(epochs=1, minibatch_size=2))
        rollout = self.collector(policy=policy).collect(4, policy_version=0)
        before = deepcopy(policy.state_dict())
        rng = torch.get_rng_state().clone()
        calls = [0]
        def failing_loss(*args):
            """先执行真实损失，再在第二批注入非有限总损失。"""
            calls[0] += 1
            terms = clipped_loss(*args)
            return replace(terms, total=terms.total * float("nan")) if calls[0] == 2 else terms
        with patch("b_fjsp.learning.ppo.clipped_loss", side_effect=failing_loss):
            with self.assertRaises(FloatingPointError):
                updater.update(rollout)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in policy.state_dict().items()))
        self.assertEqual(updater.optimizer.state_dict()["state"], {})
        self.assertEqual(updater.update_count, 0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_checkpoint_restores_outputs_optimizer_and_rng(self):
        """保存恢复后概率、价值、Adam、采样计数与随机状态保持一致。"""
        trainer = BusinessPPOTrainer(self.instances[:1], encoder_config=EncoderConfig(hidden_dim=16, category_dim=4),
                                     ppo_config=PPOConfig(epochs=1, minibatch_size=4), evaluation_attempts=1)
        trainer.train(1, 8)
        inputs = trainer.collector._encode()
        before = trainer.policy(inputs)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            trainer.save(path)
            expected_torch, expected_python = torch.rand(3), random.random()
            restored = BusinessPPOTrainer.from_checkpoint(path, self.instances[:1])
            torch.testing.assert_close(torch.rand(3), expected_torch)
            self.assertEqual(random.random(), expected_python)
            after = restored.policy(inputs)
            torch.testing.assert_close(before.logits, after.logits, atol=0, rtol=0)
            torch.testing.assert_close(before.values, after.values, atol=0, rtol=0)
            self.assertEqual(restored.updater.update_count, trainer.updater.update_count)
            self.assertTrue(restored.updater.optimizer.state)
            self.assertIsNone(restored.collector.env)
            self.assertEqual(restored.collector.cursor, trainer.collector.cursor)
            restored.train(1, 4)
            self.assertEqual(restored.updater.update_count, 2)

    def test_checkpoint_rejects_changed_inputs(self):
        """相同 ID 下修改目标权重也必须拒绝恢复，防止沿用错误训练口径。"""
        trainer = BusinessPPOTrainer(self.instances[:1], encoder_config=EncoderConfig(hidden_dim=16), evaluation_attempts=1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            trainer.save(path)
            original = self.instances[0]
            changed = replace(original, config=replace(original.config,
                              objective=replace(original.config.objective, alpha=Decimal(".1"))))
            with self.assertRaises(ValueError):
                BusinessPPOTrainer.from_checkpoint(path, [changed])

    def test_stage_switch_inherits_actor_and_restarts_critic_optimizer(self):
        """阶段二继承表示与 Actor，Critic 新建且旧轨迹不会进入新阶段。"""
        trainer = BusinessPPOTrainer(self.instances[:1], encoder_config=EncoderConfig(hidden_dim=16),
                                     ppo_config=PPOConfig(epochs=1), evaluation_attempts=1)
        trainer.train(1, 4)
        stage2 = trainer.to_stage2()
        self.assertEqual(stage2.stage, "stage2")
        self.assertEqual(stage2.updater.update_count, 0)
        self.assertEqual(stage2.updater.optimizer.state_dict()["state"], {})
        for name, value in trainer.policy.state_dict().items():
            if not name.startswith("critic."):
                self.assertTrue(torch.equal(value, stage2.policy.state_dict()[name]), name)
        self.assertTrue(any(not torch.equal(value, stage2.policy.state_dict()[name])
                            for name, value in trainer.policy.state_dict().items() if name.startswith("critic.")))
        cap = stage2.reward_configs[self.instances[0].config.instance_id].baseline
        stage2.train(1, 4)
        self.assertEqual(stage2.reward_configs[self.instances[0].config.instance_id].baseline, cap)

    def test_evaluation_failure_preserves_valid_baseline_and_rng(self):
        """策略所有尝试失败时保留已验收基准，验证采样不污染训练随机序列。"""
        trainer = BusinessPPOTrainer(self.instances[:1], encoder_config=EncoderConfig(hidden_dim=16), evaluation_attempts=2)
        rng = torch.get_rng_state().clone()
        with patch("b_fjsp.learning.trainer.run_policy_episode", return_value=(None, "NO_CANDIDATE_FOUND")):
            result = trainer.evaluate()
        self.assertEqual(result["policy_failures"], 1)
        self.assertEqual(result["retained_count"], 1)
        self.assertTrue(next(iter(result["solutions"].values())).report.valid)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_real_evaluation_is_repeatable_and_rng_isolated(self):
        """真实随机策略评估固定序列，重复结果一致且不推进训练随机流。"""
        trainer = BusinessPPOTrainer(self.instances[:1], encoder_config=EncoderConfig(hidden_dim=16), evaluation_attempts=2)
        rng = torch.get_rng_state().clone()
        first = trainer.evaluate()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        second = trainer.evaluate()
        self.assertEqual(first["score"], second["score"])
        self.assertEqual(next(iter(first["solutions"].values())).tasks,
                         next(iter(second["solutions"].values())).tasks)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_checkpoint_write_failure_keeps_previous_file(self):
        """保存中途失败时保留旧 checkpoint，并清理临时文件。"""
        trainer = BusinessPPOTrainer(self.instances[:1], encoder_config=EncoderConfig(hidden_dim=16), evaluation_attempts=1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            trainer.save(path)
            previous = path.read_bytes()
            with patch("b_fjsp.learning.checkpoint.torch.save", side_effect=OSError("测试写入失败")):
                with self.assertRaises(OSError):
                    trainer.save(path)
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_returned_evaluation_report_does_not_change_baseline(self):
        """调用方改写返回报告不会污染下一轮基准比较及独立验收。"""
        trainer = BusinessPPOTrainer(self.instances[:1], encoder_config=EncoderConfig(hidden_dim=16), evaluation_attempts=1)
        with patch("b_fjsp.learning.trainer.run_policy_episode", return_value=(None, "NO_CANDIDATE_FOUND")):
            first = trainer.evaluate()
            solution = next(iter(first["solutions"].values()))
            solution.report.recomputed_metrics["f1"] = Decimal(-999)
            again = next(iter(trainer.evaluate()["solutions"].values()))
        self.assertEqual(again.key[0], 0)

    def test_explicit_validation_does_not_fit_vocab(self):
        """显式验证划分不进入词表，重复训练与验证 ID 会被拒绝。"""
        training = self.instances[0]
        original = self.instances[4]
        jobs = {key: replace(job, material_code="VALIDATION_ONLY") for key, job in original.jobs_by_id.items()}
        from types import MappingProxyType
        validation = replace(original, config=replace(original.config, instance_id="held_out"),
                             jobs_by_id=MappingProxyType(jobs))
        trainer = BusinessPPOTrainer([training], validation_instances=[validation],
                                     encoder_config=EncoderConfig(hidden_dim=16), evaluation_attempts=1)
        self.assertEqual(trainer.schema.category("material_code", "VALIDATION_ONLY"), 1)
        with self.assertRaises(ValueError):
            BusinessPPOTrainer([training], validation_instances=[training])

    def test_model_selection_scores_policy_instead_of_retained_baseline(self):
        """策略虽不及基准，其不同质量仍须反映到模型选择分数。"""
        from b_fjsp.learning.trainer import ScheduleSolution
        trainer = BusinessPPOTrainer(self.instances[:1], encoder_config=EncoderConfig(hidden_dim=16), evaluation_attempts=1)
        baseline = next(iter(trainer.baselines.values()))
        report = deepcopy(baseline.report)
        report.recomputed_metrics["f2"] += 100
        policy_result = ScheduleSolution(baseline.instance_id, baseline.tasks, report, "policy_sample")
        with patch("b_fjsp.learning.trainer.run_policy_episode", return_value=(policy_result, "COMPLETED")):
            evaluation = trainer.evaluate()
        self.assertEqual(evaluation["retained_count"], 1)
        self.assertEqual(evaluation["score"][2], float(baseline.key[1]) + 100)

    def test_all_seven_demos_training_and_final_validation(self):
        """两个阶段各做一次真实 PPO 更新，最终 7 个实例的完整解独立验收通过。"""
        with TemporaryDirectory() as directory:
            result = smoke_training(self.instances, directory)
            self.assertEqual(len(result["logs"]), 2)
            self.assertTrue(all(log["samples"] == 128 for log in result["logs"]))
            self.assertEqual(len(result["stage2"]["solutions"]), 7)
            for solution in result["stage2"]["solutions"].values():
                self.assertTrue(solution.report.valid)
                self.assertTrue(solution.report.complete)


class Stage2Tests(unittest.TestCase):
    """全部测试自建输入和 checkpoint，不依赖已有训练文件。"""

    @classmethod
    def setUpClass(cls):
        """复用七例十组参考任务，作为独立验证过的固定输入。"""
        cls.fixtures = {p.parent.name: build_reference_schedules(p.parent)
                        for p in sorted(ROOT.glob("*/instance.json"))}

    def fixture(self, name="07_mixed_routes"):
        """返回指定实例及其首个完整参考排程。"""
        instance, scenarios = self.fixtures[name]
        return instance, scenarios[0][1]

    def config(self, instance, limit, **kwargs):
        """创建身份与目标参数都匹配的阶段二配置。"""
        baseline = F1Baseline(instance.config.instance_id, instance.config.rule_version,
                              instance.config.objective, D(str(limit)))
        return RewardConfig(stage="stage2", baseline=baseline, f2_scale=10000, **kwargs)

    def test_failure_floor_dominates_worst_complete_return(self):
        """七例最差完整回报仍高于零生产即失败，保持成功方案的原 F2 奖励。"""
        zero = ObjectiveValues(0, 0, D(0), D(0), D(0), D(0))
        for instance, _ in (self.fixture(name) for name in self.fixtures):
            config = resolve_reward_config(instance, self.config(instance, 1))
            bound = stage2_cost_bound(instance, config)
            self.assertGreater(config.failure_penalty, bound)
            worst = replace(zero, f2_contribution=bound*config.f2_scale)
            success = calculate_reward(config, zero, worst, "COMPLETED")
            failure = calculate_reward(config, zero, zero, "F1_TARGET_EXHAUSTED")
            self.assertGreater(success.total, failure.total)
            self.assertEqual(success.total, -bound)
            env = BusinessSchedulingEnv(instance, reward_config=self.config(instance, 1))
            self.assertEqual(env.reward_config, config)

    def test_legacy_and_larger_explicit_penalty_are_preserved(self):
        """对照开关可复现旧奖励，较大的显式惩罚不会被自动降低。"""
        instance, _ = self.fixture()
        legacy = self.config(instance, 1, stage2_failure_floor=False)
        self.assertEqual(resolve_reward_config(instance, legacy).failure_penalty, 1)
        high = self.config(instance, 1, failure_penalty=100)
        self.assertEqual(resolve_reward_config(instance, high).failure_penalty, 100)
        stage1 = RewardConfig()
        self.assertEqual(resolve_reward_config(instance, stage1), stage1)
        for kwargs in ({"f1_target_mask": 1}, {"stage2_failure_floor": "yes"}):
            with self.assertRaises(ValueError):
                self.config(instance, 1, **kwargs)

    def test_old_reward_serialization_keeps_historical_semantics(self):
        """旧文件缺开关时维持旧行为，新文件完整往返保存有效配置。"""
        instance, _ = self.fixture()
        original = resolve_reward_config(instance, self.config(instance, ".419"))
        self.assertEqual(reward_from_dict(reward_to_dict(original)), original)
        old = reward_to_dict(original)
        old.pop("f1_target_mask")
        old.pop("stage2_failure_floor")
        old["failure_penalty"] = "1"
        restored = reward_from_dict(old)
        self.assertFalse(restored.f1_target_mask or restored.stage2_failure_floor)
        self.assertEqual(resolve_reward_config(instance, restored).failure_penalty, 1)

    def test_target_mask_boundary_tolerance_and_stage1(self):
        """投影等于上限时放行，超限时过滤，阶段一不施加目标过滤。"""
        instance, _ = self.fixture("03_zero_wait_calendar")
        env = BusinessSchedulingEnv(instance, reward_config=self.config(instance, 0))
        observation, info = env.reset()
        self.assertEqual(info["episode_status"], "F1_TARGET_EXHAUSTED")
        self.assertFalse(any(observation.action_mask))
        self.assertFalse(info["bootstrap_allowed"])
        self.assertGreater(info["candidate_stats"]["physical_feasible"], 0)
        allowed = BusinessSchedulingEnv(instance, reward_config=self.config(instance, 0, f1_tolerance=".02"))
        observation, _ = allowed.reset()
        self.assertTrue(any(observation.action_mask))
        for candidate, mask in zip(observation.candidates, observation.action_mask):
            if mask:
                self.assertLessEqual(candidate.delta_f1, D(".02"))
        stage1 = BusinessSchedulingEnv(instance)
        _, stage1_info = stage1.reset()
        self.assertEqual(stage1_info["episode_status"], "RUNNING")

    def test_target_expansion_shares_budget_without_duplicate_previews(self):
        """首个物理可行候选超限时继续搜索，恰好两次试排即可找到后续合法候选。"""
        instance, _ = self.fixture()
        from b_fjsp.candidate_generator import build_action_groups
        config = CandidateConfig(initial_candidates=1, max_candidates=2, max_expansions=1)
        state = create_initial_state(instance)
        groups, counters = build_action_groups(instance, state.snapshot(), config)
        groups = dict(regular=[], batch=[], joint=[JointAction("J04", "B1", "S1"),
                                                  JointAction("J01", "B1", "S1")])
        with patch("b_fjsp.candidate_generator.build_action_groups", return_value=(groups, counters)), \
                patch("b_fjsp.candidate_generator.preview", wraps=preview) as calls:
            batch = generate_candidates(instance, state, config, reward_config=self.config(instance, 0))
        self.assertEqual(batch.mask, (False, True))
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(batch.stats["target_expansions"], 1)
        self.assertEqual(batch.candidates[0].issue.code, "f1_target_exceeded")
        with patch("b_fjsp.candidate_generator.build_action_groups", return_value=(groups, counters)):
            limited = generate_candidates(instance, state, replace(config, max_expansions=0),
                                          reward_config=self.config(instance, 0))
        self.assertEqual(limited.status, "F1_TARGET_EXHAUSTED")
        self.assertFalse(limited.coverage["globally_exhaustive"])
        self.assertEqual(limited.stats["previews"], 1)

    def test_case07_known_bad_action_is_rejected_without_state_change(self):
        """复现历史第一条轨迹的前五步，第六步会洗塔超限，现应在提交前拒绝。"""
        instance, _ = self.fixture()
        env = BusinessSchedulingEnv(instance, reward_config=self.config(instance, ".419"))
        observation, _ = env.reset()
        actions = [JointAction("J01", "B1", "S1"), JointAction("J08", "B2", "S1"),
                   JointAction("J07", "B2", "S2"), JointAction("J03", "B1", "S1"),
                   JointAction("J05", "B2", "S2")]
        for action in actions:
            index = next(i for i, c in enumerate(observation.candidates) if c.action == action)
            self.assertTrue(observation.action_mask[index])
            observation, _, _, _, _ = env.step(index)
        self.assertEqual(observation.objectives.f1, D(".3856"))
        bad = next(i for i, c in enumerate(observation.candidates)
                   if c.action == JointAction("J09", "B1", "S2"))
        self.assertFalse(observation.action_mask[bad])
        self.assertEqual(observation.candidates[bad].delta_f1, D(".1"))
        before = env.get_schedule()
        with self.assertRaises(InvalidActionError):
            env.step(bad)
        self.assertEqual(env.get_schedule(), before)

    def test_encoded_masks_and_multistep_objectives_all_seven(self):
        """HGNN 输入使用相同目标掩码，多步提交始终不超过冻结上限。"""
        instances = [self.fixture(name)[0] for name in self.fixtures]
        schema = FeatureSchema.fit(instances)
        for instance in instances:
            tasks = self.fixtures[instance.config.instance_id][1][0][1]
            cap = validate_schedule(instance, tasks).recomputed_metrics["f1"]
            env = BusinessSchedulingEnv(instance, reward_config=self.config(instance, cap))
            obs, info = env.reset()
            template = build_graph_template(instance, schema)
            while info["action_available"]:
                inputs = build_encoding_input(instance, obs, template, schema)
                self.assertEqual(inputs.candidates.mask.tolist(), list(obs.action_mask))
                index = min((i for i, m in enumerate(obs.action_mask) if m),
                            key=lambda i: (max(t.release_min for t in obs.candidates[i].tasks), i))
                obs, _, _, _, info = env.step(index)
                self.assertLessEqual(obs.objectives.f1, cap)
            self.assertNotEqual(info["episode_status"], "OBJECTIVE_LIMIT_EXCEEDED")
            self.assertTrue(env.validate_current_schedule(require_complete=False).valid)
            if info["episode_status"] == "F1_TARGET_EXHAUSTED":
                self.assertFalse(info["bootstrap_allowed"])
                self.assertLessEqual(info["cumulative_reward"], -env.reward_config.failure_penalty)

    def test_target_exhaustion_transition_has_no_bootstrap_in_gae(self):
        """目标预算耗尽按失败处理，采样器后继价值为零，GAE 不接续其他回合。"""
        instance, _ = self.fixture("01_regular")
        policy = BusinessActorCritic(FeatureSchema.fit([instance]), EncoderConfig(hidden_dim=16))
        config = resolve_reward_config(instance, self.config(instance, 0))
        collector = RolloutCollector(policy, [instance], {instance.config.instance_id: config},
                                    CandidateConfig(), BusinessSchedulingEnv(instance).episode_config)
        original = BusinessSchedulingEnv._generate_batch

        def exhausted_after_commit(env):
            """仅模拟一次提交后目标过滤全空，保留真实候选结构与编码路径。"""
            batch = original(env)
            if env._decision_step:
                return replace(batch, mask=tuple(False for _ in batch.mask), status="F1_TARGET_EXHAUSTED")
            return batch

        with patch.object(BusinessSchedulingEnv, "_generate_batch", exhausted_after_commit):
            rollout = collector.collect(1, policy_version=0)
        transition = rollout.transitions[0]
        self.assertEqual(rollout.episodes[0]["status"], "F1_TARGET_EXHAUSTED")
        self.assertTrue(transition.truncated)
        self.assertFalse(transition.bootstrap_allowed)
        self.assertEqual(transition.next_value, 0)
        self.assertEqual(transition.reward, -float(config.failure_penalty))
        advantages = compute_gae(rollout.transitions)
        self.assertAlmostEqual(float(advantages.value_targets[0]), transition.reward, places=5)

    def test_sinter_baseline_all_reference_scenarios(self):
        """七例十场景保留上游时间和数量，末道拆批不超容量，最终独立验收。"""
        for instance, scenarios in self.fixtures.values():
            for _, tasks, _, _ in scenarios:
                baseline = ready_priority_sintering(instance, reversed(tasks))
                self.assertTrue(baseline.report.valid and baseline.report.complete)
                original = validate_schedule(instance, tasks)
                self.assertEqual(baseline.report.recomputed_metrics["f1"], original.recomputed_metrics["f1"])
                before = {(t.machine_id, t.members, t.phases) for t in tasks if t.operation_code != "Z0557"}
                after = {(t.machine_id, t.members, t.phases) for t in baseline.tasks if t.operation_code != "Z0557"}
                self.assertEqual(before, after)
                self.assertEqual(len({t.task_id for t in baseline.tasks}), len(baseline.tasks))
                self.assertEqual(baseline.tasks, ready_priority_sintering(instance, tasks).tasks)
        instance, tasks = self.fixture("05_sinter_split")
        output = ready_priority_sintering(instance, tasks)
        self.assertEqual(len(output.tasks), 2)
        self.assertEqual(sum(m.qty_kg for t in output.tasks for m in t.members), D(400))

    def test_sinter_baseline_removes_artificial_downstream_wait(self):
        """人为把末道延后五千分钟，基线应消除等待且不改上游。"""
        instance, tasks = self.fixture("01_regular")
        delayed = []
        for task in tasks:
            if task.operation_code == "Z0557":
                task = replace(task, occupation_start_min=task.occupation_start_min+5000,
                    production_end_min=task.production_end_min+5000, release_min=task.release_min+5000,
                    phases=tuple(replace(p, start_min=p.start_min+5000, end_min=p.end_min+5000) for p in task.phases),
                    members=tuple(replace(m, flow_ready_min=m.flow_ready_min+5000) for m in task.members))
            delayed.append(task)
        baseline = ready_priority_sintering(instance, delayed)
        self.assertLess(baseline.report.recomputed_metrics["f2"], baseline.input_f2)
        with self.assertRaises(ValueError):
            ready_priority_sintering(instance, delayed[:-1])

    def test_stage2_checkpoint_preserves_effective_rewards_and_masks(self):
        """一次短更新后恢复七例配置与模型，完整交付继续交给独立校验器。"""
        instances = [self.fixture(name)[0] for name in self.fixtures]
        bank = {}
        for instance in instances:
            _, tasks = self.fixture(instance.config.instance_id)
            bank[instance.config.instance_id] = ScheduleSolution(instance.config.instance_id, tasks,
                                                 validate_schedule(instance, tasks), "test_reference")
        torch.manual_seed(0)
        trainer = BusinessPPOTrainer(instances, stage="stage2", baseline_solutions=bank,
                                     encoder_config=EncoderConfig(hidden_dim=16, category_dim=4),
                                     ppo_config=PPOConfig(epochs=1), evaluation_attempts=1)
        trainer.train(1, 16)
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "stage2.pt"
            trainer.save(checkpoint)
            restored = BusinessPPOTrainer.from_checkpoint(checkpoint, instances)
            self.assertEqual(restored.updater.update_count, 1)
            self.assertEqual(restored.reward_configs, trainer.reward_configs)
            for config in restored.reward_configs.values():
                self.assertTrue(config.f1_target_mask and config.stage2_failure_floor)
            for name, tensor in trainer.policy.state_dict().items():
                self.assertTrue(torch.equal(tensor, restored.policy.state_dict()[name]))
            results = restored.evaluate()
            self.assertEqual(len(results["solutions"]), 7)
            for key, solution in results["solutions"].items():
                instance = restored.instances[key]
                report = validate_schedule(instance, solution.tasks)
                self.assertTrue(report.valid and report.complete)
                self.assertLessEqual(report.recomputed_metrics["f1"],
                                     restored.reward_configs[key].baseline.f1_limit)


if __name__ == "__main__":
    unittest.main()
