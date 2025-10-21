#!/usr/bin/env python3
"""
EAGLE3 Tree-based Drafting Demo

This demonstrates tree-based speculative decoding where we sample top-k
candidates at each draft position, building a tree of possibilities.

Advantages over sequential drafting:
1. Higher acceptance rate (explore multiple paths)
2. Better utilization of draft model
3. More robust to uncertain predictions

Example tree (top_k=3, max_depth=2):
                    root
                   /  |  \
                  A   B   C     (depth 1)
                / |\ / |\ / |\
               D E F G H I J K  (depth 2)

Total nodes: 1 + 3 + 9 = 13 (vs 2 for sequential)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from eagle3_inference import load_draft_model
from eagle3_inference.tree_inferencer import Eagle3TreeInferencer


def main():
    print("="*80)
    print("EAGLE3 Tree-based Drafting Demo")
    print("="*80)
    print()
    print("This demo shows how tree-based drafting works:")
    print("- Sample top-k candidates at each position (not just 1)")
    print("- Build a tree of draft tokens")
    print("- Verify all paths and accept the longest valid one")
    print()
    
    # ========== Configuration ==========
    # TODO: Update these paths to your model locations
    target_model_path = "Qwen/Qwen2.5-3B-Instruct"  # HuggingFace model or local path
    draft_model_path = "/path/to/eagle3/draft/model"  # Path to your trained EAGLE3 draft model
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading models...")
    print(f"  Target: {target_model_path}")
    print(f"  Draft:  {draft_model_path}")
    print()
    
    # Load models
    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        torch_dtype=torch.float16,
        device_map=device
    )
    tokenizer = AutoTokenizer.from_pretrained(target_model_path)
    tokenizer.pad_token = tokenizer.eos_token
    
    draft_model = load_draft_model(draft_model_path, target_model, device)
    
    # Create tree inferencer
    print("="*80)
    print("Tree Configuration")
    print("="*80)
    max_depth = 3
    top_k = 5
    print(f"  Max depth: {max_depth}")
    print(f"  Top-k per node: {top_k}")
    print(f"  Max nodes: {sum(top_k**i for i in range(max_depth+1))} (theoretical)")
    print()
    
    inferencer = Eagle3TreeInferencer(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        device=device,
        max_depth=max_depth,
        top_k=top_k,
        temperature=0.0  # Greedy top-k
    )
    
    print("="*80)
    print("Starting Generation with Tree Drafting")
    print("="*80)
    print()
    print("📖 What to look for in the output:")
    print("  1. 🌳 Tree building: shows how many nodes at each level")
    print("  2. 🔍 Path verification: compares all tree paths")
    print("  3. 📊 Top 5 paths: shows best candidates and acceptance")
    print("  4. 🏆 Best path: the longest accepted sequence")
    print("  5. ✅/❌ Round summary: accepted tokens with their text")
    print()
    
    # Generate with tree drafting
    prompt = "What is Python?"
    output = inferencer.generate(
        prompt=prompt,
        max_new_tokens=30,
        verbose=True
    )
    
    print("\n" + "="*80)
    print("Final Output")
    print("="*80)
    print(output)
    print()
    
    print("="*80)
    print("Tree Drafting vs Sequential Drafting")
    print("="*80)
    print()
    print("Sequential (basic EAGLE3):")
    print("  - Draft 5 tokens sequentially")
    print("  - Total candidates: 5")
    print("  - If first token wrong, all rejected")
    print()
    print("Tree-based (this demo):")
    print(f"  - Sample top-{top_k} at each of {max_depth} levels")
    print(f"  - Total candidates: up to {sum(top_k**i for i in range(max_depth+1))} nodes")
    print("  - Can explore alternative paths")
    print("  - Higher acceptance rate")
    print()
    print("Trade-off:")
    print("  + More draft nodes → more chances to find valid path")
    print("  - More verification overhead (need to check all paths)")
    print("  * EAGLE uses special attention masks to verify in parallel")
    print()
    print("="*80)


if __name__ == "__main__":
    main()

