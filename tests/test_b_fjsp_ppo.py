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

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp"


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
            failure_penalty=7)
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


if __name__ == "__main__":
    unittest.main()
