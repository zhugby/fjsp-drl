"""业务 HGNN 与动作编码，独立导入以保持基础数据工具不依赖 PyTorch。"""
from .schema import EncoderConfig, FeatureSchema
from .graph_builder import build_encoding_input, build_graph_template, collate_encoding_inputs
from .hgnn import BusinessHGNN
from .action_encoder import CandidateActionEncoder

__all__ = ["EncoderConfig", "FeatureSchema", "build_encoding_input", "build_graph_template",
           "collate_encoding_inputs", "BusinessHGNN", "CandidateActionEncoder"]
