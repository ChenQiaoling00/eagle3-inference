# EAGLE3 Algorithm Explained

This document provides a detailed explanation of the EAGLE3 (Lossless Acceleration of LLM via Adaptive N-gram Parallel Decoding) algorithm.

## Overview

EAGLE3 is a speculative decoding method that accelerates LLM inference without changing the output distribution. It uses a lightweight "draft" model to predict multiple tokens in parallel, which are then verified by the target model.

**Key insight**: The draft model doesn't need to be perfect - even if only 40-60% of draft tokens are accepted, we still get significant speedup because we generate multiple candidates with one target model forward pass.

## Algorithm Flow

### Main Loop

```
while not done:
    1. Target Forward: Run target model, get hidden states and sample 1 token
    2. Draft Stage: Use draft model to generate K candidate tokens  
    3. Verification: Check which draft tokens match target's predictions
    4. Acceptance: Add consecutive matching tokens to sequence
```

### Detailed Steps

#### Step 1: Target Model Forward Pass

```python
# Input: "What is the"
hidden_states, logits = target_model(input_ids)

# Extract multi-layer features for draft model
# EAGLE3 uses 3 layers: low (layer 1), mid (layer n/2), high (layer n-4)
h_low = hidden_states[layer_1]      # [batch, seq, hidden]
h_mid = hidden_states[layer_n/2]    # [batch, seq, hidden]  
h_high = hidden_states[layer_n-4]   # [batch, seq, hidden]

# Concatenate: [batch, seq, 3*hidden]
concat_hidden = cat([h_low, h_mid, h_high], dim=-1)

# Sample next token
next_token = argmax(logits[:, -1, :])  # e.g., "capital"
```

#### Step 2: Draft Stage (Core Innovation)

The draft model uses **shifted embeddings** - this is critical for understanding EAGLE3!

**Example**: After target sampled "capital" from prefix "What is the":

```python
# Target model gave us hidden states for the prefix
prefix_ids = ["What", "is", "the"]  # length 3
hidden_from_target = [g_what, g_is, g_the]  # length 3

# We just sampled "capital"
sampled_token = "capital"

# Create SHIFTED embeddings (key insight!)
# We need: [e_is, e_the, e_capital] - skip "What", add "capital"
prefix_embeds = embed(prefix_ids)  # [e_what, e_is, e_the]
sampled_embed = embed(sampled_token)  # [e_capital]

shifted_embeds = cat([prefix_embeds[1:], sampled_embed])
# Result: [e_is, e_the, e_capital] (length 3)

# Now both have length 3!
hidden_states = [g_what, g_is, g_the]     # length 3
input_embeds = [e_is, e_the, e_capital]   # length 3 (shifted!)
```

**Why shifted?** At each position i:
- `hidden_states[i]` contains information ABOUT token i from target model
- `input_embeds[i]` is the embedding of token i+1 (what comes AFTER)
- This allows the model to predict what should come next

**Iterative Draft Generation**:

```python
accumulated_hidden = projected_target_features  # Start with target's g vectors
accumulated_embeds = shifted_embeddings

for step in range(max_draft_len):
    # Both sequences have SAME length
    draft_output = draft_model(
        input_embeds=accumulated_embeds,
        hidden_states=accumulated_hidden
    )
    
    # Sample draft token from LAST position
    draft_token = argmax(draft_output[-1])  # e.g., "of"
    
    # ACCUMULATE for next iteration (sequences grow!)
    accumulated_hidden = cat([accumulated_hidden, draft_output[-1:]])
    accumulated_embeds = cat([accumulated_embeds, embed(draft_token)])
    
    # Now both are 1 token longer
```

**Full example**:
```
Iteration 1:
  hidden: [g_what, g_is, g_the]
  embeds: [e_is, e_the, e_capital]
  → output: [a_what, a_is, a_the]
  → sample from a_the: draft_token = "of"

Iteration 2:
  hidden: [g_what, g_is, g_the, a_the]  # grew by 1!
  embeds: [e_is, e_the, e_capital, e_of]  # grew by 1!
  → output: [a'_what, a'_is, a'_the, a_capital]
  → sample from a_capital: draft_token = "France"

Iteration 3:
  hidden: [g_what, g_is, g_the, a_the, a_capital]  # grew again!
  embeds: [e_is, e_the, e_capital, e_of, e_France]  # grew again!
  → output: [...]
  → sample: draft_token = "is"
  
Draft tokens: ["of", "France", "is", ...]
```

#### Step 3: Verification

```python
# Concatenate input with all draft tokens
combined = cat([input_ids, draft_tokens])
# "What is the capital" + ["of", "France", "is", "Paris", "."]

# Run target model on FULL sequence
target_logits = target_model(combined)

# Get target's predictions for each draft position
target_predictions = argmax(target_logits[positions_for_draft])
# Target says: ["of", "France", ",", "which", "..."]

# Compare
matches = (target_predictions == draft_tokens)
# ["of", "France", "is", "Paris", "."]  (draft)
# ["of", "France", ",", "which", ...]   (target)
#   ✓      ✓        ✗                    (matches)

# Accept consecutive matches from start
num_accepted = 2  # "of" and "France"
```

#### Step 4: Acceptance and Next Iteration

```python
# Add accepted tokens
if num_accepted > 0:
    input_ids = cat([input_ids, draft_tokens[:num_accepted]])
    # "What is the capital of France"
    
# Next iteration starts fresh:
# - Target model processes full sequence again
# - Gets new hidden states (including accepted tokens)
# - Generates new draft tokens
# - Repeat...
```

## Key Design Choices

### 1. Shifted Embeddings

The shifted embedding design is critical:
- **Without shifting**: Model would try to predict current token from current token (circular!)
- **With shifting**: Model predicts next token from current context (correct!)

This is similar to decoder-only transformers but applied to the draft model's dual input.

### 2. Accumulated Growth

Unlike some speculative decoding methods that use fixed-window or KV cache, EAGLE3 **accumulates** both hidden states and embeddings:

```python
# Step 1: length 3
# Step 2: length 4  
# Step 3: length 5
# ...
```

This allows the draft model to use increasingly rich context as it generates more tokens.

### 3. Multi-Layer Features

EAGLE3 uses features from 3 different layers of the target model:
- **Low layer (1)**: Captures token-level information
- **Mid layer (n/2)**: Captures intermediate representations  
- **High layer (n-4)**: Captures semantic information

This multi-granularity information helps the draft model make better predictions.

### 4. Vocabulary Mapping

The draft model often uses a smaller vocabulary (e.g., 32K tokens) than the target (e.g., 150K tokens):

- **d2t mapping**: `draft_token_id → target_token_id`
- **t2d mapping**: Boolean mask of which target tokens are in draft vocab

During generation:
```python
draft_token = draft_model.predict(...)  # Returns draft vocab ID
target_token = d2t[draft_token]  # Map to target vocab ID
```

## Performance Characteristics

**Speedup Formula**:
```
speedup = (1 + avg_accepted_tokens) / 1
```

- Accept 0 tokens: 1x (no speedup, wasted computation)
- Accept 2 tokens: 3x speedup  
- Accept 4 tokens: 5x speedup

**Typical Results**:
- Acceptance rate: 40-60%
- Average speedup: 2-3x
- No change to output distribution (lossless!)

## Comparison to Other Methods

| Method | Draft Model | Parallelism | Lossless |
|--------|-------------|-------------|----------|
| EAGLE3 | Learned (small) | Multi-token | ✓ |
| Medusa | Multiple heads | Multi-token | ✓ |
| Speculative Sampling | Same architecture | Multi-token | ✓ |
| Lookahead | N-gram based | Multi-token | ✓ |

EAGLE3's advantage: Efficient draft model that leverages target's hidden states.

## Implementation Tips

1. **Debug shifted embeddings carefully**: Off-by-one errors are common!
2. **Match dtypes**: Ensure draft and target models use same dtype (float16/float32)
3. **Vocab mapping is critical**: Without correct d2t/t2d, acceptance rate will be 0%
4. **Monitor acceptance rate**: Should be >30% for meaningful speedup

## References

- EAGLE3 Paper: "Lossless Acceleration of LLM via Adaptive N-gram Parallel Decoding"
- EAGLE (predecessor): Uses similar ideas but simpler architecture
- Speculative Decoding: Original framework for draft-then-verify

