# EAGLE3 Usage Guide

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/eagle3-inference.git
cd eagle3-inference

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

### 2. Basic Usage

```python
from eagle3_inference import Eagle3Inferencer, load_draft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load models
target_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

draft_model = load_draft_model(
    draft_model_path="path/to/draft/model",
    target_model=target_model
)

# Create inferencer
inferencer = Eagle3Inferencer(
    target_model=target_model,
    draft_model=draft_model,
    tokenizer=tokenizer,
    max_draft_len=5  # Number of draft tokens per step
)

# Generate
output = inferencer.generate("What is Python?", max_new_tokens=100)
print(output)
```

## Configuration Options

### Eagle3Inferencer Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `target_model` | Model | Required | Main LLM for verification |
| `draft_model` | Model | Required | EAGLE3 draft model |
| `tokenizer` | Tokenizer | Required | Tokenizer (shared) |
| `device` | str | "cuda" | Device to run on |
| `max_draft_len` | int | 5 | Max draft tokens per step |
| `temperature` | float | 0.0 | Sampling temperature (0=greedy) |

### Generate Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | str | Required | Input text |
| `max_new_tokens` | int | 100 | Maximum tokens to generate |
| `verbose` | bool | True | Print statistics |

## Understanding the Output

When `verbose=True`, you'll see:

```
[Debug] Draft: [' capital', ' is', ' the']
[Debug] Verified: [' capital', ' of', ' Paris']  
[Debug] Accepted: 1/5

Generation Statistics:
Total tokens generated: 50
Total draft tokens: 225
Total accepted tokens: 90
Acceptance rate: 40.00%
Speedup: 2.80x
```

**Key metrics:**
- **Acceptance rate**: % of draft tokens accepted (higher is better)
- **Speedup**: Effective speedup over vanilla generation
- **Draft/Verified**: Shows what draft predicted vs what target verified

## Troubleshooting

### Low Acceptance Rate (<20%)

**Possible causes:**
1. **Vocab mapping issue**: Check d2t/t2d are loaded correctly
2. **Poor draft model**: Draft model not well-trained for this target model
3. **Dtype mismatch**: Ensure draft and target use same dtype

**Solutions:**
```python
# Check vocab mapping
print(f"Draft vocab size: {draft_model.draft_vocab_size}")
print(f"Target vocab size: {draft_model.vocab_size}")
print(f"Coverage: {draft_model.t2d.sum().item()} tokens")

# Check dtypes
print(f"Draft dtype: {next(draft_model.parameters()).dtype}")
print(f"Target dtype: {target_model.dtype}")
```

### Out of Memory

**Solutions:**
1. Reduce `max_draft_len` (try 3 instead of 5)
2. Use smaller batch size
3. Enable gradient checkpointing (if available)
4. Use fp16/bf16 instead of fp32

### Slow Performance

**Check:**
1. Models are on GPU: `model.to("cuda")`
2. Using fp16: `torch_dtype=torch.float16`
3. Batch size is reasonable
4. No unnecessary debugging prints in hot path

## Advanced Usage

### Custom Acceptance Strategy

You can modify the verification logic to use different acceptance strategies:

```python
# In inferencer.py, modify verify_tokens():

# Strategy 1: Accept all matches (not just consecutive)
all_matches = torch.where(matches)[0]
accepted_tokens = verified_tokens[:, all_matches]

# Strategy 2: Probabilistic acceptance (speculative sampling)
accept_probs = torch.min(
    target_probs / draft_probs,
    torch.ones_like(target_probs)
)
random_values = torch.rand_like(accept_probs)
accepted = random_values < accept_probs
```

### Temperature Sampling

For non-greedy generation:

```python
inferencer = Eagle3Inferencer(
    ...,
    temperature=0.7  # Higher = more random
)
```

Note: With temperature > 0, outputs may differ slightly from vanilla generation (still lossless in expectation).

### Multiple Draft Lengths

Try different draft lengths for different scenarios:

```python
# Short responses: smaller draft length
inferencer.max_draft_len = 3

# Long responses: larger draft length  
inferencer.max_draft_len = 7
```

## Performance Tips

1. **Draft model quality matters**: A well-trained draft model is key
2. **Vocab mapping is critical**: Ensure d2t/t2d are correct
3. **Monitor acceptance rate**: Aim for >30% for meaningful speedup
4. **Batch processing**: Process multiple prompts in parallel when possible
5. **Profile your code**: Use PyTorch profiler to find bottlenecks

## Comparison with Vanilla Generation

| Metric | Vanilla | EAGLE3 |
|--------|---------|--------|
| Speed | 1x | 2-3x |
| Memory | Base | +20-30% (draft model) |
| Output | Deterministic | Lossless (same distribution) |
| Setup | Easy | Need draft model |

## Next Steps

- Train your own draft model (see `docs/training.md`)
- Experiment with different architectures
- Try on different model sizes
- Contribute improvements!

## FAQ

**Q: Can I use any draft model?**  
A: The draft model must be trained specifically for the target model, with matching vocabulary mapping.

**Q: Does this work with any LLM?**  
A: Yes, as long as you have a compatible draft model. Most common architectures (LLaMA, Qwen, etc.) are supported.

**Q: Is the output exactly the same as vanilla?**  
A: With temperature=0 (greedy), yes. With sampling, the distribution is the same but specific outputs may differ.

**Q: How much speedup can I expect?**  
A: Typically 2-3x, depending on draft model quality and acceptance rate.

