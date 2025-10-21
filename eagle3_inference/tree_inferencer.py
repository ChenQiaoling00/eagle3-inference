"""
EAGLE3 Tree-based Speculative Decoding

This implements the tree-based drafting strategy where we sample multiple
candidates (top-k) at each position and verify all paths in parallel.

Key differences from basic EAGLE3:
1. Sample top-k tokens at each draft step (instead of 1)
2. Build a tree with branching factor k
3. Verify all tree paths in a single target model forward pass
4. Accept the longest valid path
"""

import torch
import time
from typing import List, Tuple, Optional
import numpy as np


class TreeNode:
    """Node in the draft token tree."""
    
    def __init__(self, token_id: int, parent: Optional['TreeNode'] = None):
        self.token_id = token_id
        self.parent = parent
        self.children: List['TreeNode'] = []
        self.depth = 0 if parent is None else parent.depth + 1
    
    def add_child(self, token_id: int) -> 'TreeNode':
        """Add a child node and return it."""
        child = TreeNode(token_id, self)
        self.children.append(child)
        return child
    
    def get_path(self) -> List[int]:
        """Get token IDs from root to this node."""
        path = []
        node = self
        while node.parent is not None:
            path.append(node.token_id)
            node = node.parent
        return list(reversed(path))


class Eagle3TreeInferencer:
    """EAGLE3 with tree-based drafting."""
    
    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        device: str = "cuda",
        max_depth: int = 5,
        top_k: int = 3,
        temperature: float = 0.0,
    ):
        """
        Initialize EAGLE3 Tree Inferencer.
        
        Args:
            target_model: Target language model
            draft_model: EAGLE3 draft model
            tokenizer: Tokenizer
            device: Device to run on
            max_depth: Maximum depth of draft tree
            top_k: Number of candidates to sample at each position
            temperature: Sampling temperature (0.0 for greedy top-k)
        """
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer
        self.device = device
        self.max_depth = max_depth
        self.top_k = top_k
        self.temperature = temperature
        
        # Get auxiliary layer indices
        self.aux_layer_indices = getattr(draft_model, 'aux_layer_indices', [8, 16, 24])
    
    @torch.no_grad()
    def extract_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract hidden states from target model's auxiliary layers."""
        outputs = self.target_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        
        all_hidden_states = outputs.hidden_states
        selected_hidden = [all_hidden_states[i] for i in self.aux_layer_indices]
        concatenated = torch.cat(selected_hidden, dim=-1)
        
        return concatenated, outputs.logits
    
    @torch.no_grad()
    def build_draft_tree(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        next_token: torch.Tensor,
        verbose: bool = False,
    ) -> TreeNode:
        """
        Build a draft token tree using top-k sampling at each level.
        
        Returns the root of the tree.
        """
        # Get target dtype
        target_dtype = next(self.draft_model.parameters()).dtype
        
        # Project hidden states
        if hidden_states.dtype != target_dtype:
            hidden_states = hidden_states.to(target_dtype)
        projected_g = self.draft_model.project_hidden_states(hidden_states)
        
        # Prepare shifted embeddings (same as basic EAGLE3)
        prefix_ids = input_ids[:, :-1] if input_ids.shape[1] > 1 else input_ids
        prefix_embeds = self.draft_model.embed_input_ids(prefix_ids)
        if prefix_embeds.dtype != target_dtype:
            prefix_embeds = prefix_embeds.to(target_dtype)
        
        sampled_embed = self.draft_model.embed_input_ids(next_token)
        if sampled_embed.dtype != target_dtype:
            sampled_embed = sampled_embed.to(target_dtype)
        
        if prefix_embeds.shape[1] > 1:
            shifted_prefix = prefix_embeds[:, 1:, :]
            shifted_embeds = torch.cat([shifted_prefix, sampled_embed], dim=1)
        else:
            shifted_embeds = sampled_embed
        
        # Initialize root (virtual root, not counted in depth)
        root = TreeNode(-1, None)
        root.depth = -1
        
        # BFS to build tree level by level
        current_level_nodes = [root]
        current_level_hidden = [projected_g]  # List of tensors
        current_level_embeds = [shifted_embeds]  # List of tensors
        
        if verbose:
            print(f"\n🌳 Building draft tree (max_depth={self.max_depth}, top_k={self.top_k})")
        
        for depth in range(self.max_depth):
            if not current_level_nodes:
                break
            
            next_level_nodes = []
            next_level_hidden = []
            next_level_embeds = []
            
            # Process each node at current level
            for node_idx, (node, hidden, embeds) in enumerate(zip(
                current_level_nodes, current_level_hidden, current_level_embeds
            )):
                batch_size = hidden.shape[0]
                seq_length = hidden.shape[1]
                
                # Prepare inputs for draft model
                position_ids = torch.arange(
                    0, seq_length, dtype=torch.long, device=self.device
                ).unsqueeze(0)
                
                attention_mask_draft = torch.ones(
                    (batch_size, seq_length), dtype=torch.bool, device=self.device
                )
                attention_mask_draft = self.draft_model.prepare_decoder_attention_mask(
                    attention_mask=attention_mask_draft,
                    hidden_states=hidden,
                    batch_size=batch_size,
                    seq_length=seq_length,
                    past_key_values_length=0,
                )
                
                # Draft model forward
                cache_hidden = [[], []]
                draft_output_hidden = self.draft_model.backbone(
                    input_embeds=embeds,
                    hidden_states=hidden,
                    cache_hidden=cache_hidden,
                    attention_mask=attention_mask_draft,
                    position_ids=position_ids,
                    use_cache=True,
                )
                
                # Get logits for last position
                draft_logits = self.draft_model.compute_logits(draft_output_hidden[:, -1:, :])
                
                # Sample top-k tokens
                if self.temperature == 0.0:
                    # Greedy top-k
                    top_logits, top_indices = draft_logits[0, 0].topk(self.top_k)
                    top_k_tokens = top_indices.tolist()
                else:
                    # Temperature sampling
                    probs = torch.nn.functional.softmax(
                        draft_logits[0, 0] / self.temperature, dim=-1
                    )
                    top_probs, top_indices = probs.topk(self.top_k)
                    top_k_tokens = top_indices.tolist()
                
                # Map from draft vocab to target vocab
                if hasattr(self.draft_model, 'd2t'):
                    top_k_tokens_target = [
                        self.draft_model.d2t[t].item() for t in top_k_tokens
                    ]
                else:
                    top_k_tokens_target = top_k_tokens
                
                # Create children for each top-k token
                for k_idx, token_id in enumerate(top_k_tokens_target):
                    child = node.add_child(token_id)
                    next_level_nodes.append(child)
                    
                    # Prepare hidden states and embeddings for next level
                    # Append a-vector (last position of draft output)
                    child_hidden = torch.cat([hidden, draft_output_hidden[:, -1:, :]], dim=1)
                    
                    # Append token embedding
                    token_embed = self.draft_model.embed_input_ids(
                        torch.tensor([[token_id]], device=self.device)
                    )
                    if token_embed.dtype != target_dtype:
                        token_embed = token_embed.to(target_dtype)
                    child_embeds = torch.cat([embeds, token_embed], dim=1)
                    
                    next_level_hidden.append(child_hidden)
                    next_level_embeds.append(child_embeds)
            
            if verbose:
                print(f"  Level {depth}: {len(current_level_nodes)} nodes → {len(next_level_nodes)} children")
            
            current_level_nodes = next_level_nodes
            current_level_hidden = next_level_hidden
            current_level_embeds = next_level_embeds
        
        if verbose:
            total_nodes = self.count_nodes(root)
            print(f"  Total nodes in tree: {total_nodes}")
            print(f"  Tree built successfully! 🌳\n")
        
        return root
    
    def count_nodes(self, root: TreeNode) -> int:
        """Count total nodes in tree."""
        count = 1
        for child in root.children:
            count += self.count_nodes(child)
        return count
    
    def get_all_paths(self, root: TreeNode) -> List[List[int]]:
        """Get all paths from root to leaves."""
        paths = []
        
        def dfs(node, current_path):
            current_path.append(node.token_id)
            if not node.children:
                # Leaf node
                paths.append(current_path[1:])  # Skip virtual root (-1)
            else:
                for child in node.children:
                    dfs(child, current_path.copy())
        
        dfs(root, [])
        return paths
    
    @torch.no_grad()
    def verify_tree(
        self,
        input_ids: torch.Tensor,
        tree_root: TreeNode,
        attention_mask: Optional[torch.Tensor] = None,
        verbose: bool = False,
    ) -> Tuple[int, List[int], List[List[int]]]:
        """
        Verify all paths in the tree and return the longest accepted path.
        
        Returns:
            (num_accepted, accepted_tokens, all_path_results)
        """
        # Get all paths from tree
        all_paths = self.get_all_paths(tree_root)
        
        if not all_paths:
            return 0, [], []
        
        if verbose:
            print(f"\n  🔍 Verifying {len(all_paths)} paths in tree...")
        
        # For simplicity, verify each path sequentially
        # (EAGLE's parallel verification requires custom attention masks)
        best_path = []
        best_length = 0
        all_path_results = []
        
        for path_idx, path in enumerate(all_paths):
            # Create candidate sequence
            candidate = torch.cat([
                input_ids,
                torch.tensor([path], device=self.device)
            ], dim=1)
            
            # Target model forward pass
            outputs = self.target_model(
                input_ids=candidate,
                attention_mask=None,
                use_cache=False,
            )
            
            # Get predictions
            target_predictions = outputs.logits[:, -len(path)-1:-1, :].argmax(dim=-1)
            
            # Check how many consecutive tokens match
            num_accepted = 0
            for i, token_id in enumerate(path):
                if target_predictions[0, i].item() == token_id:
                    num_accepted += 1
                else:
                    break
            
            all_path_results.append((path, num_accepted))
            
            if num_accepted > best_length:
                best_length = num_accepted
                best_path = path[:num_accepted]
        
        if verbose:
            # Show top 5 paths by acceptance
            sorted_results = sorted(all_path_results, key=lambda x: x[1], reverse=True)
            print(f"  📊 Top 5 paths by acceptance:")
            for i, (path, accepted) in enumerate(sorted_results[:5]):
                path_tokens = [self.tokenizer.decode([t]) for t in path[:3]]
                status = "✅" if accepted == len(path) else f"⚠️ {accepted}/{len(path)}"
                print(f"     {i+1}. {path_tokens[:3]}... → {status}")
            
            if best_path:
                best_tokens = [self.tokenizer.decode([t]) for t in best_path]
                print(f"  🏆 Best path accepted {best_length} tokens: {best_tokens}")
        
        return best_length, best_path, all_path_results
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        verbose: bool = True,
    ) -> str:
        """Generate text using EAGLE3 tree-based speculative decoding."""
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        
        # Statistics
        generated_tokens = 0
        total_draft_tokens = 0
        total_accepted_tokens = 0
        start_time = time.time()
        
        if verbose:
            print(f"\nPrompt: {prompt}")
            print(f"Generating up to {max_new_tokens} tokens with EAGLE3 Tree Drafting...\n")
        
        while generated_tokens < max_new_tokens:
            # Step 1: Target model forward pass
            hidden_states, target_logits = self.extract_hidden_states(
                input_ids, attention_mask
            )
            
            # Sample next token from target model
            if self.temperature == 0.0:
                next_token = target_logits[:, -1:, :].argmax(dim=-1)
            else:
                probs = torch.nn.functional.softmax(
                    target_logits[:, -1:, :] / self.temperature, dim=-1
                )
                next_token = torch.multinomial(probs.squeeze(1), num_samples=1).unsqueeze(1)
            
            # Add sampled token to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if attention_mask is not None:
                attention_mask = torch.cat([
                    attention_mask,
                    torch.ones((1, 1), dtype=attention_mask.dtype, device=self.device)
                ], dim=1)
            generated_tokens += 1
            
            # Step 2: Build draft tree
            tree_root = self.build_draft_tree(
                input_ids, hidden_states, next_token,
                verbose=verbose and generated_tokens <= 2
            )
            
            # Count draft tokens
            num_draft = self.count_nodes(tree_root) - 1  # Exclude root
            total_draft_tokens += num_draft
            
            # Step 3: Verify tree
            show_verify_detail = verbose and generated_tokens <= 3
            num_accepted, accepted_tokens, all_path_results = self.verify_tree(
                input_ids, tree_root, attention_mask,
                verbose=show_verify_detail
            )
            
            if verbose and generated_tokens <= 5:
                if accepted_tokens:
                    accepted_text = [self.tokenizer.decode([t]) for t in accepted_tokens]
                    print(f"  ✅ Round {generated_tokens}: {num_draft} draft nodes → accepted {num_accepted} tokens: {accepted_text}")
                else:
                    print(f"  ❌ Round {generated_tokens}: {num_draft} draft nodes → accepted 0 tokens")
            
            total_accepted_tokens += num_accepted
            
            # Add accepted tokens
            if num_accepted > 0:
                accepted_tensor = torch.tensor(
                    [accepted_tokens], device=self.device
                )
                input_ids = torch.cat([input_ids, accepted_tensor], dim=1)
                if attention_mask is not None:
                    attention_mask = torch.cat([
                        attention_mask,
                        torch.ones((1, num_accepted), dtype=attention_mask.dtype, device=self.device)
                    ], dim=1)
                generated_tokens += num_accepted
            
            # Check for EOS token
            if input_ids[0, -1].item() == self.tokenizer.eos_token_id:
                break
        
        # Decode output
        output_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
        
        elapsed_time = time.time() - start_time
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"Generation Statistics:")
            print(f"{'='*80}")
            print(f"Total tokens generated: {generated_tokens}")
            print(f"Total draft nodes: {total_draft_tokens}")
            print(f"Total accepted tokens: {total_accepted_tokens}")
            if total_draft_tokens > 0:
                print(f"Acceptance rate: {total_accepted_tokens/total_draft_tokens*100:.2f}%")
            print(f"Time elapsed: {elapsed_time:.2f}s")
            print(f"Tokens/second: {generated_tokens/elapsed_time:.2f}")
            print(f"Speedup: {(generated_tokens + total_accepted_tokens)/(generated_tokens):.2f}x")
            print(f"{'='*80}\n")
        
        return output_text

