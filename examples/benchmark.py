"""
Benchmark EAGLE3 vs Vanilla Autoregressive Generation

This script compares the speed and output of EAGLE3 speculative decoding
against standard autoregressive generation.
"""

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.append("..")
from eagle3_inference import Eagle3Inferencer, load_draft_model


def vanilla_generate(model, tokenizer, prompt, max_new_tokens=100, device="cuda"):
    """Standard autoregressive generation for comparison."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    start_time = time.time()
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # Greedy
        pad_token_id=tokenizer.eos_token_id,
    )
    elapsed = time.time() - start_time
    
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return text, elapsed, max_new_tokens


def eagle3_generate(inferencer, prompt, max_new_tokens=100):
    """EAGLE3 speculative generation."""
    start_time = time.time()
    text = inferencer.generate(prompt, max_new_tokens=max_new_tokens, verbose=False)
    elapsed = time.time() - start_time
    
    return text, elapsed, max_new_tokens


def main():
    # ========== Configuration ==========
    # TODO: Update these paths to your model locations
    target_model_path = "Qwen/Qwen2.5-3B-Instruct"  # HuggingFace model or local path
    draft_model_path = "/path/to/eagle3/draft/model"  # Path to your trained EAGLE3 draft model
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("="*80)
    print("EAGLE3 vs Vanilla Generation Benchmark")
    print("="*80)
    print()
    
    # Load models
    print("Loading models...")
    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(target_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    draft_model = load_draft_model(
        draft_model_path=draft_model_path,
        target_model=target_model,
        device=device
    )
    
    inferencer = Eagle3Inferencer(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        device=device,
        max_draft_len=5,
        temperature=0.0,
    )
    print("✓ Models loaded\n")
    
    # Test prompts
    prompts = [
        "What is the capital of France?",
        "Explain the theory of relativity in simple terms:",
        "Write a Python function to compute fibonacci numbers:",
        "What are the main causes of climate change?",
    ]
    
    max_new_tokens = 100
    
    # Run benchmark
    print(f"Running benchmark with {len(prompts)} prompts, {max_new_tokens} tokens each...\n")
    
    vanilla_times = []
    eagle3_times = []
    
    for i, prompt in enumerate(prompts, 1):
        print(f"\n{'='*80}")
        print(f"Prompt {i}/{len(prompts)}: {prompt[:60]}...")
        print(f"{'='*80}")
        
        # Vanilla generation
        print("\n[1] Vanilla Autoregressive:")
        vanilla_text, vanilla_time, vanilla_tokens = vanilla_generate(
            target_model, tokenizer, prompt, max_new_tokens, device
        )
        vanilla_times.append(vanilla_time)
        print(f"  Time: {vanilla_time:.2f}s")
        print(f"  Speed: {vanilla_tokens/vanilla_time:.2f} tokens/s")
        print(f"  Output: {vanilla_text[:100]}...")
        
        # EAGLE3 generation  
        print("\n[2] EAGLE3 Speculative Decoding:")
        eagle3_text, eagle3_time, eagle3_tokens = eagle3_generate(
            inferencer, prompt, max_new_tokens
        )
        eagle3_times.append(eagle3_time)
        print(f"  Time: {eagle3_time:.2f}s")
        print(f"  Speed: {eagle3_tokens/eagle3_time:.2f} tokens/s")
        print(f"  Speedup: {vanilla_time/eagle3_time:.2f}x")
        print(f"  Output: {eagle3_text[:100]}...")
        
        # Compare outputs
        if vanilla_text == eagle3_text:
            print("\n  ✓ Outputs match (lossless!)")
        else:
            print("\n  ⚠ Outputs differ (this may happen with sampling)")
    
    # Summary
    avg_vanilla_time = sum(vanilla_times) / len(vanilla_times)
    avg_eagle3_time = sum(eagle3_times) / len(eagle3_times)
    avg_speedup = avg_vanilla_time / avg_eagle3_time
    
    print(f"\n{'='*80}")
    print("Benchmark Summary")
    print(f"{'='*80}")
    print(f"Vanilla generation:")
    print(f"  Average time: {avg_vanilla_time:.2f}s")
    print(f"  Average speed: {max_new_tokens/avg_vanilla_time:.2f} tokens/s")
    print(f"\nEAGLE3 generation:")
    print(f"  Average time: {avg_eagle3_time:.2f}s")
    print(f"  Average speed: {max_new_tokens/avg_eagle3_time:.2f} tokens/s")
    print(f"\nAverage speedup: {avg_speedup:.2f}x")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

