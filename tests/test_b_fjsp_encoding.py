"""特征手算、成员排列、梯度、空集合和不相交批量图测试。"""
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import unittest

import torch

from b_fjsp import BusinessSchedulingEnv, RewardConfig, F1Baseline, load_instance
from b_fjsp.encoding import (BusinessHGNN, CandidateActionEncoder, EncoderConfig, FeatureSchema,
                             build_encoding_input, build_graph_template, collate_encoding_inputs)
from b_fjsp.encoding.schema import (CANDIDATE_FEATURES, MACHINE_FEATURES, MEMBER_FEATURES,
                                    OM_FEATURES, OP_FEATURES)
from validate_b_fjsp_encoding import encode_episode
from validate_b_fjsp_environment import earliest_release_index

ROOT = Path(__file__).resolve().parents[1] / "data_b_fjsp" / "train"


class EncodingTests(unittest.TestCase):
    """原始数据只读，模型固定种子，所有预期都明确对应业务字段。"""
    @classmethod
    def setUpClass(cls):
        """载入 demo 并建立专用于本测试集的词表。"""
        cls.instances = {p.parent.name: load_instance(p) for p in sorted(ROOT.glob("*/instance.json"))}
        cls.schema = FeatureSchema.fit(cls.instances.values())
        cls.config = EncoderConfig(hidden_dim=32, layers=2, category_dim=4)

    def models(self):
        """构造固定参数的评估模型，关闭训练行为差异。"""
        torch.manual_seed(19)
        return BusinessHGNN(self.schema, self.config).eval(), CandidateActionEncoder(self.schema, self.config).eval()

    def sample(self, name="01_regular", schema=None):
        """返回同一初始状态的环境、观察、模板和张量输入。"""
        schema = schema or self.schema
        instance = self.instances[name]
        env = BusinessSchedulingEnv(instance)
        obs, _ = env.reset()
        template = build_graph_template(instance, schema)
        return env, obs, template, build_encoding_input(instance, obs, template, schema)

    def test_all_demo_full_episodes(self):
        """每个案例初始、中间和结束观察均编码，最终完整排程独立验收通过。"""
        graph, actions = self.models()
        count = 0
        for instance in self.instances.values():
            result = encode_episode(instance, self.schema, graph, actions)
            self.assertTrue(result["report"].valid)
            self.assertEqual(result["encoded_states"], result["steps"] + 1)
            count += 1
        self.assertEqual(count, 7)

    def test_operation_and_rate_features(self):
        """检查初始覆盖、晚齐套、未知就绪及 200kg/300kg每小时的 40 分钟产能。"""
        _, _, template, item = self.sample()
        index = template.operation_index["J01-Z0551"]
        row = item.graph.operation_numeric[index]
        self.assertAlmostEqual(row[OP_FEATURES.index("required_weight")].item(), 200 / 12000)
        self.assertAlmostEqual(row[OP_FEATURES.index("ready")].item(), 90 / 10000)
        self.assertEqual(row[OP_FEATURES.index("ready_known")], 1)
        covered = item.graph.operation_numeric[template.operation_index["J01-Z0548"]]
        self.assertEqual(covered[OP_FEATURES.index("inventory")], 1)
        self.assertAlmostEqual(covered[OP_FEATURES.index("covered_weight")].item(), 200 / 12000)
        final = item.graph.operation_numeric[template.operation_index["J01-Z0557"]]
        self.assertEqual(final[OP_FEATURES.index("ready_known")], 0)
        edge_index = template.options.index(("J01-Z0551", "P2"))
        edge = item.graph.edges["processes"].features[edge_index]
        self.assertAlmostEqual(edge[OM_FEATURES.index("reference_processing")].item(), 40 / 10000)
        self.assertEqual(edge[OM_FEATURES.index("rate_mode")], 1)

    def test_machine_and_history_features(self):
        """负历史时刻保留符号，累计投入比和设备历史标记可复算。"""
        _, _, template, item = self.sample("02_spray_setup")
        row = item.graph.machine_numeric[template.machine_index["S1"]]
        self.assertAlmostEqual(row[MACHINE_FEATURES.index("last_wash_end")].item(), -400 / 10000)
        self.assertAlmostEqual(row[MACHINE_FEATURES.index("wash_ratio")].item(), 11000 / 12000)
        self.assertEqual(row[MACHINE_FEATURES.index("wash_history_known")], 1)

    def test_dynamic_features_and_template_reuse(self):
        """模板跨决策复用，提交后的数量及设备特征发生对应变化。"""
        env, obs, template, before = self.sample("03_zero_wait_calendar")
        obs, _, _, _, _ = env.step(earliest_release_index(obs))
        after = build_encoding_input(env.instance, obs, template, self.schema)
        self.assertFalse(torch.equal(before.graph.operation_numeric, after.graph.operation_numeric))
        self.assertFalse(torch.equal(before.graph.machine_numeric, after.graph.machine_numeric))
        self.assertEqual(template.operation_ids, after.graph.metadata[0].operation_ids)
        for relation in before.graph.edges:
            self.assertTrue(torch.equal(before.graph.edges[relation].index, after.graph.edges[relation].index))

    def test_unknown_vocab_keeps_explicit_equality(self):
        """不同未知料号均为 UNK，但显式同料号边特征仍区分实际关系。"""
        instance = self.instances["02_spray_setup"]
        schema = FeatureSchema.fit([])
        env = BusinessSchedulingEnv(instance)
        obs, _ = env.reset()
        template = build_graph_template(instance, schema)
        item = build_encoding_input(instance, obs, template, schema)
        code_column = 5
        self.assertTrue((item.graph.operation_categories[:, code_column] == 1).all())
        first = template.options.index(("J01-Z0549", "S1"))
        second = template.options.index(("J02-Z0549", "S1"))
        edges = item.graph.edges["processes"].features
        self.assertEqual(edges[first, OM_FEATURES.index("same_code")], 1)
        self.assertEqual(edges[second, OM_FEATURES.index("same_code")], 0)
        self.assertEqual(edges[second, OM_FEATURES.index("pretreatment")], torch.tensor(120 / 10000))

    def test_zero_wait_edges_and_roles(self):
        """前后序关系方向正确，在制球磨保留历史设备角色及未知产能标记。"""
        _, obs, template, item = self.sample("06_in_progress")
        source = template.operation_index["J01-Z0548"]
        target = template.operation_index["J01-Z0549"]
        edges = item.graph.edges["precedes"]
        position = ((edges.index[0] == source) & (edges.index[1] == target)).nonzero().item()
        self.assertEqual(edges.features[position, 0], 1)
        self.assertTrue(torch.equal(item.graph.edges["succeeds"].index, edges.index.flip(0)))
        candidate = next(i for i, c in enumerate(obs.candidates) if c.action_type == "wip_spray")
        self.assertEqual(item.candidates.operation_indices[candidate, 0], source)
        self.assertEqual(item.candidates.machine_indices[candidate, 0], template.machine_index["B1"])
        self.assertEqual(item.candidates.pair_features[candidate, 0, OM_FEATURES.index("edge_known")], 0)

    def test_failure_mask_and_validity_features(self):
        """失败候选保留行与角色，试排时间无效标记为零，掩码原样返回。"""
        _, obs, _, item = self.sample("06_in_progress")
        index = obs.action_mask.index(False)
        self.assertEqual(item.candidates.numeric[index, CANDIDATE_FEATURES.index("trial_valid")], 0)
        graph, encoder = self.models()
        result = encoder(graph(item.graph), item.candidates)
        self.assertEqual(result.mask.tolist(), list(obs.action_mask))
        self.assertTrue(torch.isfinite(result.embeddings).all())

    def test_batch_member_features(self):
        """成员原需求、剩余量及本批占比使用整数刻度精确计算。"""
        _, obs, _, item = self.sample("04_mixing_split_merge")
        index = next(i for i, c in enumerate(obs.candidates) if len(getattr(c.action, "members", ())) == 2)
        selected = item.candidates.member_candidates == index
        rows = item.candidates.member_numeric[selected]
        self.assertAlmostEqual(rows[:, MEMBER_FEATURES.index("batch_ratio")].sum().item(), 1)
        self.assertTrue((rows[:, MEMBER_FEATURES.index("remaining_ratio")] <= 1).all())
        self.assertTrue((rows[:, MEMBER_FEATURES.index("original_ratio")] > 0).all())

    def test_member_permutation_invariance(self):
        """同时验证构建器成员归一化和网络对扁平成员排列的不变性。"""
        env, obs, template, item = self.sample("04_mixing_split_merge")
        changed = tuple(replace(c, action=replace(c.action, members=tuple(reversed(c.action.members))))
                        for c in obs.candidates)
        rebuilt = build_encoding_input(env.instance, replace(obs, candidates=changed), template, self.schema)
        self.assertTrue(torch.equal(item.candidates.member_numeric, rebuilt.candidates.member_numeric))
        graph, encoder = self.models()
        encoded_graph = graph(item.graph)
        baseline = encoder(encoded_graph, item.candidates).embeddings
        permutation = torch.arange(len(item.candidates.member_operations) - 1, -1, -1)
        permuted = replace(item.candidates,
                           **{name: getattr(item.candidates, name)[permutation] for name in
                              ("member_operations", "member_candidates", "member_numeric", "member_pair_features")})
        torch.testing.assert_close(baseline, encoder(encoded_graph, permuted).embeddings, atol=1e-6, rtol=1e-5)

    def test_schema_roundtrip_and_mismatch(self):
        """词表与缩放序列化后保持一致，不同特征布局必须拒绝混用。"""
        restored = FeatureSchema.from_json(self.schema.to_json())
        self.assertEqual(restored, self.schema)
        env, obs, template, item = self.sample()
        other = replace(self.schema, time_scale=1000)
        with self.assertRaises(ValueError):
            build_encoding_input(env.instance, obs, template, other)
        graph, _ = self.models()
        with self.assertRaises(ValueError):
            graph(replace(item.graph, schema_key=other.to_json()))

    def test_state_metadata_mismatch(self):
        """同实例不同状态版本的节点输出与候选不能混用。"""
        env, obs, template, item = self.sample()
        later, _, _, _, _ = env.step(earliest_release_index(obs))
        other = build_encoding_input(env.instance, later, template, self.schema)
        graph, encoder = self.models()
        with self.assertRaises(ValueError):
            encoder(graph(item.graph), other.candidates)

    def test_empty_candidates_and_isolated_nodes(self):
        """完成状态输出 [0,d]，库存节点无加工边时仍可参与工艺消息传递。"""
        env, obs, template, _ = self.sample("05_sinter_split")
        info = {"action_available": True}
        while info["action_available"]:
            obs, _, _, _, info = env.step(earliest_release_index(obs))
        item = build_encoding_input(env.instance, obs, template, self.schema)
        graph, encoder = self.models()
        graph_output = graph(item.graph)
        output = encoder(graph_output, item.candidates)
        self.assertEqual(output.embeddings.shape, (0, self.config.hidden_dim))
        self.assertEqual(output.mask.shape, (0,))
        self.assertTrue(torch.isfinite(graph_output.global_embedding).all())

    def test_batch_matches_individual_and_no_cross_edges(self):
        """不同规模图批量计算与逐图一致，所有关系边均限制在所属图。"""
        items = [self.sample(name)[3] for name in self.instances]
        batched = collate_encoding_inputs(items)
        graph, encoder = self.models()
        with torch.no_grad():
            output = graph(batched.graph)
            actions = encoder(output, batched.candidates)
            op_offset = machine_offset = action_offset = 0
            for i, item in enumerate(items):
                single = graph(item.graph)
                single_actions = encoder(single, item.candidates)
                n, m, k = len(single.operations), len(single.machines), len(single_actions.embeddings)
                torch.testing.assert_close(output.operations[op_offset:op_offset+n], single.operations, atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(output.machines[machine_offset:machine_offset+m], single.machines, atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(output.global_embedding[i], single.global_embedding[0], atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(actions.embeddings[action_offset:action_offset+k], single_actions.embeddings, atol=2e-6, rtol=1e-5)
                op_offset += n
                machine_offset += m
                action_offset += k
        g = batched.graph
        for relation, edge in g.edges.items():
            source = g.machine_graph if relation == "eligible_on" else g.operation_graph
            target = g.machine_graph if relation == "processes" else g.operation_graph
            self.assertTrue(torch.equal(source[edge.index[0]], target[edge.index[1]]))

    def test_batch_with_empty_candidates_and_nested_collation(self):
        """批量输入含空候选图时成员偏移正确，已拼接输入也可再次拼接。"""
        env, obs, template, _ = self.sample("05_sinter_split")
        while obs.candidates:
            obs, _, done, truncated, _ = env.step(0)
            if done or truncated:
                break
        empty = build_encoding_input(env.instance, obs, template, self.schema)
        first, second = self.sample()[3], self.sample("04_mixing_split_merge")[3]
        batch = collate_encoding_inputs([collate_encoding_inputs([first, empty]), second])
        graph, encoder = self.models()
        output = encoder(graph(batch.graph), batch.candidates)
        self.assertEqual(len(output.embeddings), len(first.candidates.types) + len(second.candidates.types))
        self.assertEqual(len(batch.graph.metadata), 3)
        self.assertTrue((batch.candidates.member_candidates < len(output.embeddings)).all())

    def test_gradients_reach_all_encoding_branches(self):
        """包含三类候选的批量损失能反向传到全部编码参数，且梯度有限。"""
        items = [self.sample(name)[3] for name in ("01_regular", "02_spray_setup", "04_mixing_split_merge", "06_in_progress")]
        batch = collate_encoding_inputs(items)
        graph, encoder = self.models()
        graph.train()
        encoder.train()
        result = graph(batch.graph)
        actions = encoder(result, batch.candidates)
        loss = actions.embeddings.square().mean() + result.global_embedding.square().mean()
        loss.backward()
        for name, parameter in list(graph.named_parameters()) + list(encoder.named_parameters()):
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_all_masked_candidates_stay_finite(self):
        """全部候选无试排时间时保留行与假掩码，编码不执行概率归一化。"""
        env, obs, template, _ = self.sample("04_mixing_split_merge")
        candidates = tuple(replace(c, status="CONSTRAINT_VIOLATION", tasks=(),
                                   delta_f1=None, delta_f2=None, failure_code="test_failure")
                           for c in obs.candidates)
        obs = replace(obs, candidates=candidates, action_mask=tuple(False for _ in candidates))
        item = build_encoding_input(env.instance, obs, template, self.schema)
        graph, encoder = self.models()
        result = encoder(graph(item.graph), item.candidates)
        self.assertFalse(result.mask.any())
        self.assertTrue(torch.isfinite(result.embeddings).all())
        self.assertTrue((item.candidates.numeric[:, CANDIDATE_FEATURES.index("trial_valid")] == 0).all())

    def test_stage2_global_context_and_layout(self):
        """第一层额度及缩放正确进入全局上下文，词表恢复不改变类别索引。"""
        from b_fjsp.encoding.schema import GLOBAL_FEATURES
        instance = self.instances["01_regular"]
        baseline = F1Baseline(instance.config.instance_id, instance.config.rule_version,
                              instance.config.objective, Decimal("0.5"))
        env = BusinessSchedulingEnv(instance, reward_config=RewardConfig(
            stage="stage2", baseline=baseline, f2_scale=10, f1_tolerance=".01"))
        obs, _ = env.reset()
        item = build_encoding_input(instance, obs, build_graph_template(instance, self.schema), self.schema)
        row = item.graph.context[0]
        self.assertEqual(row[GLOBAL_FEATURES.index("stage2")], 1)
        self.assertEqual(row[GLOBAL_FEATURES.index("limit_known")], 1)
        self.assertAlmostEqual(row[GLOBAL_FEATURES.index("remaining_f1")].item(), .5)
        self.assertAlmostEqual(row[GLOBAL_FEATURES.index("f2_scale")].item(), .001)

    def test_malformed_observation_and_collation_rejected(self):
        """不完整观察、掩码错位及不同词表批量拼接应提前报错。"""
        env, obs, template, item = self.sample()
        for changed in (replace(obs, operations=obs.operations[:-1]),
                        replace(obs, action_mask=()), replace(obs, instance_id="other")):
            with self.assertRaises(ValueError):
                build_encoding_input(env.instance, changed, template, self.schema)
        other_schema = replace(self.schema, weight_scale=1000)
        other = self.sample(schema=other_schema)[3]
        with self.assertRaises(ValueError):
            collate_encoding_inputs([item, other])
        with self.assertRaises(ValueError):
            collate_encoding_inputs([])
        with self.assertRaises(ValueError):
            EncoderConfig(hidden_dim=0)
        with self.assertRaises(ValueError):
            replace(self.schema, time_scale=0)

    def test_batch_graph_isolation_under_other_graph_change(self):
        """修改第二张图的状态后，第一张图的节点、全局及候选输出保持一致。"""
        first = self.sample()[3]
        env, obs, template, second = self.sample("07_mixed_routes")
        later, _, _, _, _ = env.step(earliest_release_index(obs))
        updated = build_encoding_input(env.instance, later, template, self.schema)
        graph, encoder = self.models()
        before = collate_encoding_inputs([first, second])
        after = collate_encoding_inputs([first, updated])
        with torch.no_grad():
            g1, g2 = graph(before.graph), graph(after.graph)
            z1, z2 = encoder(g1, before.candidates), encoder(g2, after.candidates)
        torch.testing.assert_close(g1.global_embedding[0], g2.global_embedding[0], atol=2e-6, rtol=1e-5)
        size = len(first.candidates.types)
        torch.testing.assert_close(z1.embeddings[:size], z2.embeddings[:size], atol=2e-6, rtol=1e-5)

    def test_reproducibility_and_device_transfer(self):
        """评估模式重复前向一致，CPU 搬移保留掩码和元数据。"""
        _, _, _, item = self.sample("07_mixed_routes")
        graph, encoder = self.models()
        moved = item.to("cpu")
        first = encoder(graph(item.graph), item.candidates)
        second = encoder(graph(moved.graph), moved.candidates)
        torch.testing.assert_close(first.embeddings, second.embeddings, atol=0, rtol=0)
        self.assertEqual(first.metadata, second.metadata)


if __name__ == "__main__":
    unittest.main()
