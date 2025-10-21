"""
Basic EAGLE3 Inference Example

This script demonstrates the simplest way to use EAGLE3 for faster LLM inference.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.append("..")
from eagle3_inference import Eagle3Inferencer, load_draft_model


def main():
    # ========== Configuration ==========
    # TODO: Update these paths to your model locations
    # You can use HuggingFace model names or local paths
    target_model_path = "Qwen/Qwen2.5-3B-Instruct"  # Or local path: "/path/to/target/model"
    draft_model_path = "/path/to/eagle3/draft/model"  # Path to your trained EAGLE3 draft model
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("="*80)
    print("EAGLE3 Basic Inference Example")
    print("="*80)
    print()
    
    # Step 1: Load target model and tokenizer
    print("Step 1: Loading target model...")
    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    tokenizer = AutoTokenizer.from_pretrained(target_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"✓ Loaded target model: {target_model_path}")
    print()
    
    # Step 2: Load EAGLE3 draft model
    print("Step 2: Loading EAGLE3 draft model...")
    draft_model = load_draft_model(
        draft_model_path=draft_model_path,
        target_model=target_model,
        device=device
    )
    print(f"✓ Loaded draft model: {draft_model_path}")
    print()
    
    # Step 3: Create EAGLE3 inferencer
    print("Step 3: Creating EAGLE3 inferencer...")
    inferencer = Eagle3Inferencer(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        device=device,
        max_draft_len=5,      # Generate up to 5 draft tokens at a time
        temperature=0.0,      # Greedy decoding
    )
    print("✓ Inferencer ready")
    print()
    
    # Step 4: Run inference on multiple prompts
    prompts = [
        "What is the capital of France?",
        "Explain quantum computing in simple terms:",
        "Write a short poem about AI:",
    ]
    
    print("Step 4: Generating text with EAGLE3 speculative decoding...")
    print()
    
    for i, prompt in enumerate(prompts, 1):
        print(f"\n{'='*80}")
        print(f"Example {i}/{len(prompts)}")
        print(f"{'='*80}\n")
        
        output = inferencer.generate(
            prompt=prompt,
            max_new_tokens=50,
            verbose=True
        )
        
        print(f"\n{'='*80}")
        print("Generated Text:")
        print(f"{'='*80}")
        print(output)
        print()


if __name__ == "__main__":
    main()

