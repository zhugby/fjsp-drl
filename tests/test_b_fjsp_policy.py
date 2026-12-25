"""策略网络掩码、可变候选重评估和端到端梯度测试。"""
from dataclasses import replace
from pathlib import Path
import unittest

import torch

from b_fjsp import BusinessSchedulingEnv, load_instance
from b_fjsp.encoding import (EncoderConfig, FeatureSchema, build_encoding_input,
                             build_graph_template, collate_encoding_inputs)
from b_fjsp.learning.policy import BusinessActorCritic, NoAvailableAction, PolicyOutput, legal_distribution

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp" / "train"


class PolicyTests(unittest.TestCase):
    """使用固定种子及真实观察验证 Actor-Critic 的公开接口。"""
    @classmethod
    def setUpClass(cls):
        """为测试建立 demo 词表，真实训练的词表只从训练划分建立。"""
        cls.instances = {p.parent.name: load_instance(p) for p in sorted(ROOT.glob("*/instance.json"))}
        cls.schema = FeatureSchema.fit(cls.instances.values())

    def policy(self):
        """使用小模型加速数值验证，网络结构与正式入口一致。"""
        torch.manual_seed(5)
        return BusinessActorCritic(self.schema, EncoderConfig(hidden_dim=16, category_dim=4))

    def input(self, name):
        """取得同一初始版本的图与候选。"""
        instance = self.instances[name]
        observation, _ = BusinessSchedulingEnv(instance).reset()
        return build_encoding_input(instance, observation, build_graph_template(instance, self.schema), self.schema)

    def test_masked_candidate_never_sampled(self):
        """案例 06 的假掩码位置在多次采样中始终不可选。"""
        policy, inputs = self.policy(), self.input("06_in_progress")
        for _ in range(30):
            decision = policy.act(inputs)
            self.assertTrue(inputs.candidates.mask[decision.action_index])
            self.assertEqual(decision.candidate_id, inputs.graph.metadata[0].candidate_ids[decision.action_index])

    def test_single_candidate_has_zero_logprob_and_entropy(self):
        """只有一个合法动作时概率为一，采样统计有限且为零。"""
        decision = self.policy().act(self.input("05_sinter_split"))
        self.assertEqual(decision.action_index, 0)
        self.assertEqual(decision.log_prob, 0)
        self.assertEqual(decision.entropy, 0)

    def test_all_false_and_empty_still_allow_value(self):
        """Actor 明确拒绝无动作状态，Critic 对同一状态仍可估值。"""
        policy = self.policy()
        inputs = self.input("01_regular")
        masked = replace(inputs, candidates=replace(inputs.candidates,
                         mask=torch.zeros_like(inputs.candidates.mask)))
        with self.assertRaises(NoAvailableAction):
            policy.act(masked)
        self.assertTrue(torch.isfinite(policy.value(masked)).all())
        instance = self.instances["05_sinter_split"]
        env = BusinessSchedulingEnv(instance)
        obs, info = env.reset()
        while info["action_available"]:
            obs, _, _, _, info = env.step(0)
        empty = build_encoding_input(instance, obs, build_graph_template(instance, self.schema), self.schema)
        with self.assertRaises(NoAvailableAction):
            policy.act(empty)
        self.assertTrue(torch.isfinite(policy.value(empty)).all())

    def test_evaluation_matches_sampling_statistics(self):
        """未更新参数时，旧 log probability 和价值可被精确重评估。"""
        policy = self.policy()
        inputs = self.input("07_mixed_routes")
        decision = policy.act(inputs)
        evaluation = policy.evaluate_actions(inputs, [decision.action_index])
        self.assertAlmostEqual(evaluation.log_probs.item(), decision.log_prob, places=6)
        self.assertAlmostEqual(evaluation.values.item(), decision.value, places=6)
        self.assertAlmostEqual(evaluation.entropies.item(), decision.entropy, places=6)

    def test_variable_candidate_batch_matches_single(self):
        """每图局部动作下标在批量重评估中保持正确映射。"""
        policy = self.policy()
        inputs = [self.input(name) for name in ("01_regular", "05_sinter_split", "06_in_progress")]
        decisions = [policy.act(item, deterministic=True) for item in inputs]
        result = policy.evaluate_actions(collate_encoding_inputs(inputs), [d.action_index for d in decisions])
        torch.testing.assert_close(result.log_probs, torch.tensor([d.log_prob for d in decisions]), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(result.values, torch.tensor([d.value for d in decisions]), atol=1e-6, rtol=1e-5)

    def test_mask_blocks_large_logits_and_gradients(self):
        """被屏蔽位置即使分数很大，也不影响合法分布和梯度。"""
        logits = torch.tensor([0.0, 1e30, 1.0], requires_grad=True)
        output = PolicyOutput(logits, torch.zeros(1), torch.tensor([True, False, True]),
                              torch.zeros(3, dtype=torch.long), ())
        local, distribution = legal_distribution(output, 0)
        self.assertEqual(local.tolist(), [0, 2])
        (-distribution.log_prob(torch.tensor(0))).backward()
        self.assertEqual(logits.grad[1], 0)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_invalid_saved_actions_rejected(self):
        """越界、假掩码和布尔下标不能用于训练重评估。"""
        policy, inputs = self.policy(), self.input("06_in_progress")
        masked = (~inputs.candidates.mask).nonzero().item()
        for indices in ([masked], [999], [True], []):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                policy.evaluate_actions(inputs, indices)

    def test_gradient_reaches_shared_encoders_and_heads(self):
        """策略和价值联合损失向 HGNN、候选编码和两个头传递有限梯度。"""
        policy = self.policy()
        inputs = collate_encoding_inputs([self.input(name) for name in
                                          ("01_regular", "02_spray_setup", "04_mixing_split_merge")])
        result = policy.evaluate_actions(inputs, [0, 0, 0])
        loss = -result.log_probs.mean() + result.values.square().mean() - .01 * result.entropies.mean()
        loss.backward()
        for prefix in ("graph_encoder", "action_encoder", "actor", "critic"):
            parameters = [p for name, p in policy.named_parameters() if name.startswith(prefix)]
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
            self.assertGreater(sum(p.grad.abs().sum().item() for p in parameters), 0)


if __name__ == "__main__":
    unittest.main()
