# EAGLE3 Tree-based Drafting

## Overview

Tree-based drafting is a core optimization in the EAGLE algorithm. By sampling **top-k candidates** at each position instead of just 1, it builds a draft token tree that significantly improves acceptance rate.

## Basic Principles

### Sequential Drafting (Basic Version)
```
Prefix: "How can"
Step 1: sample 1 token → "I"
Step 2: sample 1 token → "help"
Step 3: sample 1 token → "you"
Total: 3 candidates
```

If the first token is wrong, all subsequent tokens are rejected.

### Tree-based Drafting (Optimized Version)
```
Prefix: "How can"
Step 1: sample top-3 → ["I", "we", "you"]
         ├─ "I"   → Step 2: sample top-3 → ["help", "do", "assist"]
         ├─ "we"  → Step 2: sample top-3 → ["help", "do", "assist"]  
         └─ "you" → Step 2: sample top-3 → ["help", "do", "please"]
Total: 3 + 3*3 = 12 candidates (paths)
```

Even if "I" is wrong, we still have "we" and "you" as alternatives.

**Key Advantages**:
1. **Higher coverage**: More possible token sequences
2. **Better acceptance**: Even if one path fails, others may succeed
3. **Longer sequences**: Can find longer valid paths

## Algorithm Details

### 1. Tree Building (BFS)

Build the draft tree using breadth-first search (BFS):

```python
def build_draft_tree(self, input_ids, max_depth=5, top_k=3):
    # Start from current sequence
    root = TreeNode(token_id=None, parent=None, depth=0)
    
    queue = [root]
    
    for depth in range(max_depth):
        current_level = []
        
        for node in queue:
            # Get path from root to current node
            path = node.get_path()
            
            # Generate candidates for next token
            logits = self.draft_model(input_ids + path)
            
            # Sample top-k tokens
            top_k_tokens = torch.topk(logits, k=top_k)
            
            # Create child nodes
            for token in top_k_tokens:
                child = TreeNode(token, parent=node, depth=depth+1)
                current_level.append(child)
        
        queue = current_level  # Next level
    
    return root
```

**Key Points**:
- **BFS ensures**: All nodes at depth d are generated before depth d+1
- **Each node stores**: token_id, parent pointer, depth
- **Path recovery**: Backtrack from leaf to root

### 2. Tree Verification

Verify all paths in the tree:

```python
def verify_tree(self, input_ids, tree_root):
    # Collect all leaf-to-root paths
    all_paths = collect_all_paths(tree_root)
    
    best_path = []
    best_length = 0
    
    # Verify each path
    for path in all_paths:
        # Run target model on: input_ids + path
        target_logits = target_model(input_ids + path)
        
        # Check how many tokens match
        accepted = count_matching_tokens(path, target_logits)
        
        if accepted > best_length:
            best_length = accepted
            best_path = path[:accepted]
    
    return best_path
```

**Note**: Current implementation verifies paths sequentially. Full EAGLE uses **parallel verification** with custom attention masks for better efficiency.

### 3. Parallel Verification (Advanced)

Full EAGLE implementation uses parallel verification:

```python
def parallel_verify(self, input_ids, tree_root):
    # Build tree positions and attention mask
    tree_positions, tree_mask = build_tree_attention_mask(tree_root)
    
    # Single forward pass for entire tree
    logits = target_model(
        input_ids=input_ids,
        tree_positions=tree_positions,
        attention_mask=tree_mask
    )
    
    # Find longest accepted path
    best_path = find_longest_path(logits, tree_root)
    
    return best_path
```

**Benefits**:
- Only 1 target model forward pass
- All paths verified simultaneously
- Requires custom attention mask implementation

## Example Comparison

### Scenario
- Prefix: "The capital of France is"
- Draft steps: 3
- Top-k: 3

### Sequential Drafting
```
Draft: ["Paris", ",", "which"]
Result: Accept "Paris", reject "," → 1 token accepted
```

### Tree-based Drafting
```
Level 1 (3 candidates):
├─ "Paris"
├─ "called"
└─ "known"

Level 2 (9 candidates):
├─ "Paris" → [",", ".", "and"]
├─ "called" → ["Paris", "the", "a"]  
└─ "known" → ["as", "for", "to"]

Level 3 (27 candidates):
Each of the 9 above branches into 3 more...

Total paths: 27
Best path found: "Paris" → "." → "It" → 3 tokens accepted!
```

**Result**: 3x improvement in acceptance!

## Implementation Details

### Node Structure
```python
class TreeNode:
    def __init__(self, token_id, parent, depth):
        self.token_id = token_id
        self.parent = parent
        self.depth = depth
        self.children = []
    
    def get_path(self):
        """Backtrack to root to get full path"""
        path = []
        node = self
        while node.parent is not None:
            path.append(node.token_id)
            node = node.parent
        return list(reversed(path))
```

### Tree Statistics
For `max_depth=D` and `top_k=K`:
- **Total nodes**: K + K² + K³ + ... + K^D = (K^(D+1) - K) / (K - 1)
- **Total paths**: K^D
- **Example** (D=5, K=3): 243 paths

### Performance Considerations

**Memory**:
- Sequential: O(D) tokens
- Tree: O(K^D) tokens
- **Trade-off**: More memory for better acceptance

**Computation**:
- Sequential verification: K^D forward passes
- Parallel verification: 1 forward pass
- **Speed**: Parallel is much faster!

**Acceptance Rate**:
- Sequential: ~10-20%
- Tree (K=3): ~30-50%
- Tree (K=5): ~40-60%
- **Quality**: More exploration → better results

## Usage

### Sequential Drafting (Default)
```python
from eagle3_inference import Eagle3Inferencer

inferencer = Eagle3Inferencer(
    target_model=target_model,
    draft_model=draft_model,
    tokenizer=tokenizer,
    max_draft_len=5  # Generate 5 draft tokens
)

output = inferencer.generate(
    prompt="The capital of France is",
    max_new_tokens=50
)
```

### Tree-based Drafting
```python
from eagle3_inference import Eagle3TreeInferencer

tree_inferencer = Eagle3TreeInferencer(
    target_model=target_model,
    draft_model=draft_model,
    tokenizer=tokenizer,
    max_draft_len=5,  # Tree depth
    top_k=3           # Candidates per position
)

output = tree_inferencer.generate(
    prompt="The capital of France is",
    max_new_tokens=50
)
```

### Parameters

- `max_draft_len`: Tree depth (default: 5)
  - Deeper tree → more paths, slower
  - Recommended: 4-6

- `top_k`: Candidates per position (default: 3)
  - Higher k → better coverage, more memory
  - Recommended: 2-5

- `temperature`: Sampling temperature (default: 0.0)
  - 0.0: greedy (deterministic)
  - >0: sampling (more diverse)

## Benchmarking

Run the tree demo to see the improvement:

```bash
python examples/tree_demo.py
```

Expected output:
```
🌳 Building draft tree...
  Level 0: 1 nodes
  Level 1: 3 nodes
  Level 2: 9 nodes
  Level 3: 27 nodes
  Level 4: 81 nodes
  Level 5: 243 nodes
  Total: 364 nodes, 243 paths

🔍 Verifying 243 paths...
  📊 Top 5 paths by acceptance:
     1. ['Paris', '.', 'It']... → ✅ 3/3
     2. ['Paris', '.', 'The']... → ✅ 3/3
     3. ['Paris', ',', 'which']... → ⚠️ 1/3
     ...
  
  🏆 Best path accepted 3 tokens: ['Paris', '.', 'It']

✅ Round 1: 243 draft nodes → accepted 3 tokens
```

## References

- **EAGLE Paper**: "EAGLE: Lossless Acceleration of LLM Decoding by Feature Extrapolation"
- **EAGLE3**: Extension with multi-layer feature fusion
- **Speculative Decoding**: General framework for draft-verify acceleration

## Next Steps

1. Try different `top_k` values to find optimal balance
2. Experiment with `max_draft_len` for your use case
3. Profile memory usage for large trees
4. Consider implementing parallel verification for production use

For more details, see:
- `docs/algorithm.md` - EAGLE3 algorithm explanation
- `docs/usage_guide.md` - Complete usage guide
- `examples/tree_demo.py` - Working tree example
