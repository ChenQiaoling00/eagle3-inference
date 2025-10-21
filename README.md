# eagle3-inference - EAGLE3 Speculative Decoding Implementation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

A clean, educational implementation of EAGLE3 (Lossless Acceleration of LLM via Adaptive N-gram Parallel Decoding) speculative decoding for efficient LLM inference.

> **Note**: This is an educational implementation focusing on clarity and understanding. For production use with maximum performance, consider the official EAGLE implementation.

## Overview

EAGLE3 is a speculative decoding method that uses a lightweight draft model to predict multiple tokens in parallel, which are then verified by the target model. This implementation provides a clear, well-documented codebase to understand and use EAGLE3.

**Key Features:**
- ✅ Sequential and tree-based drafting modes
- ✅ Complete EAGLE3 inference pipeline
- ✅ Support for custom draft models
- ✅ Vocabulary mapping (d2t/t2d) for draft-target alignment
- ✅ Clean, readable code with extensive comments
- ✅ Example scripts and detailed documentation

## Quick Start

```python
from eagle3_inference import Eagle3Inferencer, load_draft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. Load target model (HuggingFace model or local path)
target_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

# 2. Load EAGLE3 draft model (path to your trained draft model)
draft_model = load_draft_model(
    draft_model_path="/path/to/your/eagle3/draft/model",
    target_model=target_model
)

# 3. Create inferencer
inferencer = Eagle3Inferencer(
    target_model=target_model,
    draft_model=draft_model,
    tokenizer=tokenizer,
    max_draft_len=5  # Generate up to 5 draft tokens per step
)

# 4. Generate
output = inferencer.generate(
    prompt="What is the capital of France?",
    max_new_tokens=100
)
print(output)
```

### Tree-based Drafting (Advanced)

For better acceptance rates, use tree-based drafting with top-k sampling:

```python
from eagle3_inference import Eagle3TreeInferencer

# Create tree inferencer
tree_inferencer = Eagle3TreeInferencer(
    target_model=target_model,
    draft_model=draft_model,
    tokenizer=tokenizer,
    max_draft_len=5,  # Tree depth
    top_k=3           # Sample 3 candidates per position
)

# Generate with tree exploration
output = tree_inferencer.generate(
    prompt="What is the capital of France?",
    max_new_tokens=100
)
print(output)
```

Tree drafting explores multiple candidate paths, typically achieving 2-3x higher acceptance rates than sequential drafting. See `docs/TREE_DRAFTING.md` for details.

## How EAGLE3 Works

EAGLE3 uses **shifted embeddings** and **accumulated hidden states** for efficient draft generation:

```
Step 1: Target model generates token "I" from prefix "How can"
  - g-vectors: [g_how, g_can]     (from target model auxiliary layers)
  - e-vectors: [e_can, e_I]        (shifted: skip e_how, add e_I)
  - Draft input: concat([g_how, g_can], [e_can, e_I])
  - Draft output: [a_can, a_I]     (output aligned with last 2 positions)
  - Predict from a_I → draft token "do"

Step 2: Accumulate and continue (cumulative growth)
  - g-vectors: [g_how, g_can, a_I]     (append a_I from step 1)
  - e-vectors: [e_can, e_I, e_do]      (append e_do embedding)
  - Draft input: concat([g_how, g_can, a_I], [e_can, e_I, e_do])
  - Draft output: [a_can, a_I, a_do]   (sequences grow: 2→3)
  - Predict from a_do → draft token "it"

Step 3: Continue growing until max_draft_len tokens
  - Sequences keep growing: 2→3→4→5...
  
Step 4: Verify all draft tokens ["do", "it", ...] with target model
  - Accept consecutive matches
  - Continue from accepted position
```

**Key Insights:** 
1. **Shifted embeddings**: e-vectors are shifted by 1 position relative to g-vectors (skip first g, add new e)
2. **Cumulative growth**: Within a single drafting round, both sequences grow from length 2→3→4→...
3. **a-vectors replace g-vectors**: For unverified draft tokens, we use draft model's output (a-vectors) instead of target model's hidden states (g-vectors)

## Project Structure

```
eagle3-inference/
├── eagle3_inference/
│   ├── __init__.py
│   ├── inferencer.py        # Sequential EAGLE3 drafting
│   ├── tree_inferencer.py   # Tree-based drafting (top-k sampling)
│   ├── draft_model.py       # Draft model loading utilities
│   └── modeling/            # Draft model architecture
│       ├── config.py        # Model configuration
│       ├── draft_model.py   # Base draft model classes
│       ├── llama_eagle.py   # LLaMA-based EAGLE3 implementation
│       └── mask_utils.py    # Attention mask utilities
├── examples/
│   ├── basic_usage.py       # Simple sequential example
│   ├── tree_demo.py         # Tree-based drafting demo
│   └── benchmark.py         # Performance comparison
├── docs/
│   ├── algorithm.md         # Detailed algorithm explanation
│   ├── usage_guide.md       # Usage instructions
│   └── TREE_DRAFTING.md     # Tree-based drafting guide
└── README.md
```

## Examples

Run the examples to see EAGLE3 in action:
```bash
# Basic usage
python examples/basic_usage.py

# Tree-based drafting
python examples/tree_demo.py

# Performance comparison
python examples/benchmark.py
```

## License

MIT License - See LICENSE file for details.



