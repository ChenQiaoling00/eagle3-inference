"""
EAGLE3 Draft Model Base Classes

Simplified version extracted from NorthRL/verl/eagle3 for inference only.
"""

import glob
import json
import os
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import PreTrainedModel

from .mask_utils import _expand_mask, _make_causal_mask


class Eagle3DraftModel(PreTrainedModel, ABC):
    """
    Base class for EAGLE3 draft model.
    
    The draft model takes two inputs:
    - input_embeds: Token embeddings (shifted by 1 position)
    - hidden_states: Features from target model (multi-layer concatenated)
    
    And produces draft predictions through a small decoder.
    """
    
    @abstractmethod
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed input token IDs."""
        pass
    
    @abstractmethod
    def project_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Project concatenated hidden states (3 layers) to draft hidden size.
        Input: (batch, seq_len, 3 * target_hidden_size)
        Output: (batch, seq_len, hidden_size)
        """
        pass
    
    @abstractmethod
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute output logits from hidden states."""
        pass
    
    @abstractmethod
    def backbone(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        cache_hidden: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Draft model backbone (decoder layer).
        
        Args:
            input_embeds: Token embeddings (batch, seq_len, hidden_size)
            hidden_states: Projected target features (batch, seq_len, hidden_size)
            cache_hidden: KV cache (optional)
            attention_mask: Attention mask
            position_ids: Position IDs
            use_cache: Whether to use KV cache
            
        Returns:
            Output hidden states (batch, seq_len, hidden_size)
        """
        pass
    
    def prepare_decoder_attention_mask(
        self,
        attention_mask: torch.Tensor,
        hidden_states: torch.Tensor,
        batch_size: int,
        seq_length: int,
        past_key_values_length: int,
    ) -> torch.Tensor:
        """Prepare causal attention mask for draft model."""
        combined_attention_mask = None
        
        if seq_length > 1:
            combined_attention_mask = _make_causal_mask(
                (batch_size, seq_length),
                hidden_states.dtype,
                device=hidden_states.device,
                past_key_values_length=past_key_values_length,
            )
        
        if attention_mask is not None:
            expanded_attn_mask = _expand_mask(
                attention_mask, hidden_states.dtype, tgt_len=seq_length
            ).to(hidden_states.device)
            combined_attention_mask = (
                expanded_attn_mask
                if combined_attention_mask is None
                else expanded_attn_mask + combined_attention_mask
            )
        
        return combined_attention_mask
    
    def freeze_embedding(self) -> None:
        """Freeze embeddings (for training)."""
        self.embed_tokens.weight.requires_grad = False
    
    @torch.no_grad()
    def load_embedding(
        self, model_path: str, embedding_key: str = "model.embed_tokens.weight"
    ) -> None:
        """
        Load embeddings from target model.
        
        Args:
            model_path: Path to target model or HuggingFace repo ID
            embedding_key: Key for embedding weights in state dict
        """
        if os.path.exists(model_path):
            # Local directory
            glob_path = os.path.join(model_path, "*.index.json")
            index_json_path = glob.glob(glob_path)
            
            if len(index_json_path) == 0:
                raise FileNotFoundError(f"No index.json file found in {model_path}")
            if len(index_json_path) > 1:
                raise FileNotFoundError(f"Multiple index.json files found in {model_path}")
            
            index_json_path = index_json_path[0]
            
            with open(index_json_path, "r") as f:
                index_json = json.load(f)
            ckpt_file = index_json["weight_map"][embedding_key]
            
            if ckpt_file.endswith(".safetensors"):
                with safe_open(os.path.join(model_path, ckpt_file), framework="pt") as f:
                    emb_tokens = f.get_tensor(embedding_key)
            else:
                state_dict = torch.load(os.path.join(model_path, ckpt_file))
                emb_tokens = state_dict[embedding_key]
            
            self.embed_tokens.weight.copy_(emb_tokens)
        else:
            # HuggingFace repo
            local_cache_path = snapshot_download(repo_id=model_path)
            self.load_embedding(local_cache_path, embedding_key)


class AutoEagle3DraftModel:
    """Factory for creating EAGLE3 draft models."""
    
    @staticmethod
    def from_config(config):
        """
        Create draft model from configuration.
        
        This dynamically imports the appropriate model class based on
        the model architecture in the config.
        """
        # Import the LLaMA-based implementation
        from .llama_eagle import LlamaForCausalLMEagle3
        
        return LlamaForCausalLMEagle3(config)

