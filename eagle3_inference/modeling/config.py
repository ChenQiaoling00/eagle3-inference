"""Draft model configuration."""

import json
from typing import Optional
from transformers import PretrainedConfig


class AutoDraftModelConfig(PretrainedConfig):
    """Configuration for EAGLE3 draft model."""
    
    def __init__(
        self,
        vocab_size: int = 32000,
        draft_vocab_size: int = 32000,
        hidden_size: int = 512,
        target_hidden_size: int = 2048,
        intermediate_size: int = 1376,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 4,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 2048,
        pad_token_id: int = 0,
        rope_theta: float = 10000.0,
        **kwargs  # Accept extra fields like 'architectures', 'model_type', etc.
    ):
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        
        self.vocab_size = vocab_size
        self.draft_vocab_size = draft_vocab_size
        self.hidden_size = hidden_size
        self.target_hidden_size = target_hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
    
    @classmethod
    def from_file(cls, config_path: str):
        """Load configuration from JSON file."""
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: dict):
        """Create config from dictionary."""
        return cls(**config_dict)

