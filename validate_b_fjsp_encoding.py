"""在 PyCharm 中验证图及候选编码，每步观察均编码，最终任务独立验收。"""
from pathlib import Path
import unittest

import torch

from b_fjsp import BusinessSchedulingEnv, load_instance
from b_fjsp.encoding import (BusinessHGNN, CandidateActionEncoder, EncoderConfig, FeatureSchema,
                             build_encoding_input, build_graph_template)
from validate_b_fjsp_environment import earliest_release_index

# 使用项目 .venv 解释器；可选单个案例目录，关闭 RUN_TESTS 可只验证完整回合。
INPUT_PATH = Path(__file__).resolve().parent / "data_b_fjsp" / "train"
RUN_TESTS = True


def encode_episode(instance, schema, graph_encoder, action_encoder):
    """用固定规则推进环境，在初始、每个后继及最终空候选状态执行编码。"""
    template = build_graph_template(instance, schema)
    env = BusinessSchedulingEnv(instance)
    observation, info = env.reset(seed=0)
    states = 0
    with torch.no_grad():
        while True:
            encoded = build_encoding_input(instance, observation, template, schema)
            graph = graph_encoder(encoded.graph)
            actions = action_encoder(graph, encoded.candidates)
            if (not torch.isfinite(graph.operations).all() or not torch.isfinite(graph.machines).all()
                    or not torch.isfinite(graph.global_embedding).all()
                    or not torch.isfinite(actions.embeddings).all()):
                raise AssertionError("编码出现非有限数值")
            if not torch.equal(actions.mask, encoded.candidates.mask):
                raise AssertionError("动作掩码在编码后发生变化")
            if actions.embeddings.shape != (len(observation.candidates), graph_encoder.config.hidden_dim):
                raise AssertionError("候选输出形状错误")
            states += 1
            if not info["action_available"]:
                break
            observation, _, terminated, truncated, info = env.step(earliest_release_index(observation))
    report = env.validate_current_schedule()
    if info["episode_status"] != "COMPLETED" or not report.valid:
        raise AssertionError(f"环境回合未通过独立验收 {info['episode_status']}")
    return dict(encoded_states=states, steps=observation.decision_step, report=report)


def main():
    """为 demo 建专用词表，运行未训练编码器并执行特征及神经网络回归测试。"""
    root = Path(INPUT_PATH)
    paths = [root / "instance.json"] if (root / "instance.json").is_file() else sorted(root.glob("*/instance.json"))
    if not paths:
        raise ValueError(f"未找到实例 {root}")
    instances = [load_instance(path) for path in paths]
    # 此词表仅用于 demo 功能验证；实际训练应只从训练集 fit 并随模型保存。
    schema = FeatureSchema.fit(instances)
    config = EncoderConfig()
    torch.manual_seed(0)
    graph_encoder = BusinessHGNN(schema, config).eval()
    action_encoder = CandidateActionEncoder(schema, config).eval()
    count = 0
    for instance in instances:
        result = encode_episode(instance, schema, graph_encoder, action_encoder)
        count += result["encoded_states"]
        values = result["report"].recomputed_metrics
        print(f"{instance.config.instance_id} 编码状态={result['encoded_states']}，"
              f"决策步数={result['steps']}，F1={values['f1']}，F2={values['f2']}，独立验收通过")
    print(f"{len(instances)} 个案例共 {count} 份观察编码通过。")
    if RUN_TESTS:
        tests = Path(__file__).resolve().parent / "tests"
        suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_b_fjsp_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise AssertionError("回归测试失败")


if __name__ == "__main__":
    main()
