"""
Draft Model Loading and Utilities

This module provides utilities for loading EAGLE3 draft models with proper
vocabulary mapping.
"""

import os
import torch
import torch.nn as nn
from safetensors import safe_open


def load_draft_model(
    draft_model_path: str,
    target_model,
    device: str = "cuda",
):
    """
    Load a trained EAGLE3 draft model with vocabulary mapping.
    
    EAGLE3 draft models typically use a smaller vocabulary (e.g., 32K tokens)
    compared to the target model (e.g., 150K tokens). We need to load:
    1. The draft model weights
    2. d2t mapping: draft token ID -> target token ID
    3. t2d mapping: which target tokens are covered by draft vocab
    
    Args:
        draft_model_path: Path to the draft model checkpoint directory
        target_model: Target model (used for getting vocab size and config)
        device: Device to load model on
        
    Returns:
        Loaded draft model with vocabulary mappings
    """
    from .modeling import AutoEagle3DraftModel, AutoDraftModelConfig
    
    # Load config
    config_path = os.path.join(draft_model_path, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    
    config = AutoDraftModelConfig.from_file(config_path)
    
    # Create model
    draft_model = AutoEagle3DraftModel.from_config(config)
    
    # Load weights - try safetensors first
    safetensors_path = os.path.join(draft_model_path, "model.safetensors")
    if os.path.exists(safetensors_path):
        from safetensors.torch import load_file
        state_dict = load_file(safetensors_path)
        draft_model.load_state_dict(state_dict, strict=False)
        print(f"✓ Loaded draft model weights from {safetensors_path}")
    else:
        # Try pytorch_model.bin
        pytorch_path = os.path.join(draft_model_path, "pytorch_model.bin")
        if os.path.exists(pytorch_path):
            state_dict = torch.load(pytorch_path, map_location=device)
            draft_model.load_state_dict(state_dict, strict=False)
            print(f"✓ Loaded draft model weights from {pytorch_path}")
        else:
            raise FileNotFoundError(
                f"No model weights found at {draft_model_path}. "
                "Expected model.safetensors or pytorch_model.bin"
            )
    
    # Load embeddings from target model
    draft_model.load_embedding(target_model.config._name_or_path)
    print(f"✓ Loaded embeddings from target model")
    
    # Load vocabulary mapping
    _load_vocab_mapping(draft_model, draft_model_path, safetensors_path)
    
    # Move to device and convert to target model's dtype
    draft_model.to(device)
    target_dtype = target_model.dtype
    if target_dtype in [torch.float16, torch.bfloat16]:
        draft_model = draft_model.to(target_dtype)
        print(f"✓ Converted draft model to {target_dtype}")
    
    draft_model.eval()
    
    return draft_model


def _load_vocab_mapping(draft_model, draft_model_path: str, safetensors_path: str):
    """
    Load vocabulary mapping (d2t and t2d) from model files.
    
    The vocabulary mapping defines which tokens from the target vocabulary
    are supported by the draft model. This is critical for EAGLE3 to work correctly.
    
    d2t (draft to target): Maps draft vocab IDs to target vocab IDs
    t2d (target to draft): Boolean mask indicating which target tokens are in draft vocab
    """
    if os.path.exists(safetensors_path):
        print(f"Loading vocab mapping from model weights...")
        with safe_open(safetensors_path, framework="pt") as f:
            if "d2t" in f.keys():
                # CRITICAL: d2t stores DIFFS between draft id and target id
                # actual_target_id[i] = d2t[i] + i
                d2t_diffs = f.get_tensor("d2t")
                hot_token_id = d2t_diffs + torch.arange(
                    d2t_diffs.shape[0], dtype=d2t_diffs.dtype
                )
                
                # Create proper d2t mapping (draft_id -> target_id)
                draft_model.d2t.copy_(hot_token_id)
                
                print(f"✓ Loaded d2t from model weights")
                print(f"  Draft vocab: {draft_model.draft_vocab_size} tokens")
                print(f"  D2T mapping range: {hot_token_id.min().item()} - {hot_token_id.max().item()}")
            else:
                raise ValueError("d2t mapping not found in model weights")
            
            if "t2d" in f.keys():
                t2d_from_model = f.get_tensor("t2d")
                
                # Check if vocab size matches
                if t2d_from_model.shape[0] != draft_model.vocab_size:
                    print(f"⚠ Vocab size mismatch:")
                    print(f"  Model t2d size: {t2d_from_model.shape[0]}")
                    print(f"  Current vocab size: {draft_model.vocab_size}")
                    print(f"  Extending t2d...")
                    
                    # Extend t2d to match current vocab size
                    t2d_extended = torch.zeros(draft_model.vocab_size, dtype=torch.bool)
                    t2d_extended[:t2d_from_model.shape[0]] = t2d_from_model
                    draft_model.t2d.copy_(t2d_extended)
                else:
                    draft_model.t2d.copy_(t2d_from_model)
                
                print(f"✓ Loaded t2d from model weights")
                print(f"  Target vocab: {draft_model.vocab_size} tokens")
                coverage = draft_model.t2d.sum().item()
                print(f"  Coverage: {coverage} tokens ({coverage/draft_model.vocab_size*100:.2f}%)")
            else:
                print(f"⚠ No t2d found in model, creating from d2t...")
                # Create t2d from d2t
                t2d = torch.zeros(draft_model.vocab_size, dtype=torch.bool)
                valid_indices = hot_token_id[hot_token_id < draft_model.vocab_size]
                t2d[valid_indices] = True
                draft_model.t2d.copy_(t2d)
                print(f"✓ Created t2d from d2t")
    else:
        # Fallback: try vocab_mapping.pt file
        vocab_mapping_path = os.path.join(draft_model_path, "vocab_mapping.pt")
        if os.path.exists(vocab_mapping_path):
            print(f"Loading vocab mapping from {vocab_mapping_path}...")
            vocab_mapping = torch.load(vocab_mapping_path)
            draft_model.t2d.copy_(vocab_mapping['t2d'][:draft_model.vocab_size])
            draft_model.d2t.copy_(vocab_mapping['d2t'])
            print(f"✓ Loaded vocabulary mapping")
        else:
            raise FileNotFoundError(
                f"No vocabulary mapping found at {draft_model_path}. "
                "Expected vocab mapping in model.safetensors or vocab_mapping.pt"
            )

