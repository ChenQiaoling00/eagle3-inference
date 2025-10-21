"""
EAGLE3 Inference Engine

This module implements the core EAGLE3 speculative decoding algorithm.
"""

import time
from typing import Optional, Tuple

import torch
import torch.nn as nn


class Eagle3Inferencer:
    """
    EAGLE3 Inference engine implementing speculative decoding with draft model.
    
    The key idea is to use a lightweight draft model to generate multiple candidate
    tokens in parallel, which are then verified by the target model. Only the tokens
    that match the target model's predictions are accepted.
    
    Args:
        target_model: The main language model for verification
        draft_model: The EAGLE3 draft model for fast token generation
        tokenizer: Tokenizer for the models
        device: Device to run inference on
        max_draft_len: Maximum number of draft tokens to generate at once
        temperature: Sampling temperature (0.0 for greedy)
    """
    
    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        device: str = "cuda",
        max_draft_len: int = 5,
        temperature: float = 0.0,
    ):
        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer
        self.device = device
        self.max_draft_len = max_draft_len
        self.temperature = temperature
        
        # Move models to device and set to eval mode
        self.target_model.to(device).eval()
        self.draft_model.to(device).eval()
        
        self.vocab_size = self.target_model.config.vocab_size
        
    @torch.no_grad()
    def extract_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract multi-layer hidden states from target model.
        
        EAGLE3 uses hidden states from 3 auxiliary layers (low, mid, high) from
        the target model to guide the draft model.
        
        Args:
            input_ids: Input token ids (batch, seq_len)
            attention_mask: Attention mask (batch, seq_len)
            
        Returns:
            Tuple of:
                - Concatenated hidden states from 3 layers (batch, seq_len, 3*hidden_size)
                - Target model logits (batch, seq_len, vocab_size)
        """
        outputs = self.target_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        
        # Extract hidden states from 3 auxiliary layers
        num_hidden_states = len(outputs.hidden_states)
        offset = 1  # First hidden state is embedding output
        num_layers = num_hidden_states - 1
        
        # EAGLE3 uses: layer 1, layer num_layers//2, layer num_layers-4
        low_aux_layer = 1 + offset
        mid_aux_layer = num_layers // 2 - 1 + offset
        last_aux_layer = num_layers - 4 + offset
        
        hidden_states0 = outputs.hidden_states[low_aux_layer]
        hidden_states1 = outputs.hidden_states[mid_aux_layer]
        hidden_states2 = outputs.hidden_states[last_aux_layer]
        
        # Concatenate along last dimension: (batch, seq_len, hidden_size) -> (batch, seq_len, 3*hidden_size)
        hidden_states = torch.cat(
            (hidden_states0, hidden_states1, hidden_states2), dim=-1
        )
        
        return hidden_states, outputs.logits
    
    @torch.no_grad()
    def verify_tokens(
        self,
        input_ids: torch.Tensor,
        draft_tokens: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """
        Verify draft tokens with target model.
        
        This is the verification stage of speculative decoding. The target model
        processes the full sequence including draft tokens and predicts what each
        position should be. We then compare with the draft tokens and accept only
        consecutive matches from the start.
        
        Args:
            input_ids: Original input ids (batch, seq_len)
            draft_tokens: Draft tokens to verify (batch, num_draft)
            attention_mask: Attention mask
            
        Returns:
            Tuple of:
                - Number of accepted tokens
                - Target model's predictions for draft positions
                - Logits for the next token after accepted sequence
        """
        # Concatenate input with draft tokens for verification
        combined_ids = torch.cat([input_ids, draft_tokens], dim=1)
        
        # Extend attention mask if provided
        if attention_mask is not None:
            attention_mask = torch.cat([
                attention_mask,
                torch.ones((attention_mask.shape[0], draft_tokens.shape[1]), 
                          dtype=attention_mask.dtype, device=self.device)
            ], dim=1)
        
        # Run target model on full sequence
        outputs = self.target_model(
            input_ids=combined_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        
        target_logits = outputs.logits
        
        # Extract logits for positions we want to verify
        # We need predictions at: input_ids[-1], draft[0], draft[1], ...
        # These correspond to logits at positions: seq_len-1, seq_len, seq_len+1, ...
        start_pos = input_ids.shape[1] - 1
        end_pos = start_pos + draft_tokens.shape[1]
        relevant_logits = target_logits[:, start_pos:end_pos, :]
        
        # Get target model's predictions
        if self.temperature == 0.0:
            target_predictions = relevant_logits.argmax(dim=-1)
        else:
            target_probs = torch.nn.functional.softmax(
                relevant_logits / self.temperature, dim=-1
            )
            target_predictions = torch.multinomial(
                target_probs.view(-1, target_probs.size(-1)), num_samples=1
            ).view(target_probs.shape[0], target_probs.shape[1])
        
        # Compare draft tokens with target predictions
        matches = (target_predictions == draft_tokens).int()
        
        # Count consecutive matches from the start
        num_accepted = 0
        for i in range(matches.shape[1]):
            if matches[0, i] == 1:
                num_accepted += 1
            else:
                break  # Stop at first mismatch
        
        return num_accepted, target_predictions, target_logits[:, -1:, :]
    
    @torch.no_grad()
    def generate_draft_tokens(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        next_token: torch.Tensor,
        verbose: bool = False,
    ) -> torch.Tensor:
        """
        Generate draft tokens using EAGLE3 draft model.
        
        This is the core drafting stage. The key insights are:
        1. Input_embeds are SHIFTED relative to hidden_states
        2. Sequences GROW CUMULATIVELY (not sliding window)
        
        Example: prefix="How can", sampled token="I"
            Initial:
                g=[g_how, g_can], e=[e_can, e_I] (length 2)
            
            Step 1: draft "do"
                Input: g=[g_how, g_can], e=[e_can, e_I]
                Draft model outputs: [a_how, a_I] (length 2)
                Take a_I (last position), append to g-vectors
                Next: g=[g_how, g_can, a_I], e=[e_can, e_I, e_do] (length 3)
            
            Step 2: draft "it"  
                Input: g=[g_how, g_can, a_I], e=[e_can, e_I, e_do]
                Draft model outputs: [a'_how, a'_can, a_do] (length 3)
                Take a_do (last position), append to g-vectors
                Next: g=[g_how, g_can, a_I, a_do], e=[e_can, e_I, e_do, e_it] (length 4)
        
        Key: Original g-vectors (g_how, g_can) stay constant. Only append new a-vectors.
        
        Args:
            input_ids: Current sequence (before adding next_token)
            hidden_states: Multi-layer hidden states from target model
            next_token: Token sampled by target model
            verbose: Whether to print detailed debug information
            
        Returns:
            Draft tokens (batch, max_draft_len)
        """
        draft_tokens_list = []
        
        # Get target dtype for draft model
        target_dtype = next(self.draft_model.parameters()).dtype
        
        # Project multi-layer hidden states to draft model's hidden size
        # (batch, seq_len, 3*hidden_size) -> (batch, seq_len, hidden_size)
        if hidden_states.dtype != target_dtype:
            hidden_states = hidden_states.to(target_dtype)
        projected_g = self.draft_model.project_hidden_states(hidden_states)
        
        # Prepare shifted embeddings
        # Get prefix (before adding next_token)
        prefix_ids = input_ids[:, :-1] if input_ids.shape[1] > 1 else input_ids
        prefix_embeds = self.draft_model.embed_input_ids(prefix_ids)
        if prefix_embeds.dtype != target_dtype:
            prefix_embeds = prefix_embeds.to(target_dtype)
        
        # Embed sampled token
        sampled_embed = self.draft_model.embed_input_ids(next_token)
        if sampled_embed.dtype != target_dtype:
            sampled_embed = sampled_embed.to(target_dtype)
        
        # Create shifted embeddings: skip first prefix token, add sampled token
        # This ensures len(embeds) == len(hidden_states)
        if prefix_embeds.shape[1] > 1:
            shifted_prefix = prefix_embeds[:, 1:, :]
            shifted_embeds = torch.cat([shifted_prefix, sampled_embed], dim=1)
        else:
            shifted_embeds = sampled_embed
        
        # Initialize accumulated sequences for iterative drafting
        accumulated_hidden = projected_g  # Target features
        accumulated_embeds = shifted_embeds  # Shifted embeddings
        
        # Educational output: Show initial state
        if verbose:
            print("\n" + "="*80)
            print("EAGLE3 DRAFTING STAGE - Educational Walkthrough")
            print("="*80)
            
            # Show the prefix and sampled token
            prefix_tokens = input_ids[0, :-1].tolist() if input_ids.shape[1] > 1 else []
            sampled_token_id = next_token[0, 0].item()
            
            if prefix_tokens:
                prefix_text = [self.tokenizer.decode([t]) for t in prefix_tokens[-3:]]  # Last 3 tokens
                print(f"\n📝 Context:")
                print(f"   Prefix (last 3): {prefix_text}")
            print(f"   Sampled token: '{self.tokenizer.decode([sampled_token_id])}'")
            
            # Show g vectors (hidden states from target model)
            print(f"\n🔷 g-vectors (target model features):")
            print(f"   Shape: {accumulated_hidden.shape}")
            print(f"   Length: {accumulated_hidden.shape[1]} positions")
            if prefix_tokens and len(prefix_tokens) >= 2:
                last_tokens = prefix_tokens[-2:]
                token_names = [self.tokenizer.decode([t]) for t in last_tokens]
                print(f"   Positions: [g_{token_names[0]}, g_{token_names[1]}]")
            
            # Show embeddings (shifted)
            print(f"\n🔶 e-vectors (shifted embeddings):")
            print(f"   Shape: {accumulated_embeds.shape}")
            print(f"   Length: {accumulated_embeds.shape[1]} positions")
            if prefix_tokens and len(prefix_tokens) >= 1:
                last_token = prefix_tokens[-1]
                token_name = self.tokenizer.decode([last_token])
                sampled_name = self.tokenizer.decode([sampled_token_id])
                print(f"   Positions: [e_{token_name}, e_{sampled_name}]")
                print(f"   ⚠️  Note: embeddings are SHIFTED (skip first prefix token)")
            
            print(f"\n🎯 Key Insights:")
            print(f"   1. len(g-vectors) == len(e-vectors) == {accumulated_hidden.shape[1]} (initially)")
            print(f"   2. e-vectors are SHIFTED by 1 position relative to g-vectors")
            print(f"   3. Sequences will GROW: {accumulated_hidden.shape[1]} → {accumulated_hidden.shape[1]+1} → {accumulated_hidden.shape[1]+2} ...")
            print(f"   4. Original g-vectors stay constant, only append new a-vectors")
            print("\n" + "-"*80)
        
        # Generate multiple draft tokens iteratively
        for draft_step in range(self.max_draft_len):
            batch_size = accumulated_hidden.shape[0]
            seq_length = accumulated_hidden.shape[1]
            
            # Prepare attention mask and position ids
            position_ids = torch.arange(
                0, seq_length, dtype=torch.long, device=self.device
            ).unsqueeze(0)
            
            attention_mask_draft = torch.ones(
                (batch_size, seq_length), dtype=torch.bool, device=self.device
            )
            attention_mask_draft = self.draft_model.prepare_decoder_attention_mask(
                attention_mask=attention_mask_draft,
                hidden_states=accumulated_hidden,
                batch_size=batch_size,
                seq_length=seq_length,
                past_key_values_length=0,
            )
            
            # Run draft model forward pass
            cache_hidden = [[], []]
            draft_output_hidden = self.draft_model.backbone(
                input_embeds=accumulated_embeds,  # Shifted embeddings
                hidden_states=accumulated_hidden,  # Target features + draft outputs
                cache_hidden=cache_hidden,
                attention_mask=attention_mask_draft,
                position_ids=position_ids,
                use_cache=True,
            )
            
            # Sample draft token from last position
            draft_logits = self.draft_model.compute_logits(draft_output_hidden[:, -1:, :])
            
            if self.temperature == 0.0:
                draft_token_draft_vocab = draft_logits[:, -1:, :].argmax(dim=-1)
            else:
                draft_probs = torch.nn.functional.softmax(
                    draft_logits[:, -1:, :] / self.temperature, dim=-1
                )
                draft_token_draft_vocab = torch.multinomial(draft_probs.squeeze(1), num_samples=1).unsqueeze(1)
            
            # Map from draft vocab to target vocab if needed
            draft_token_before_mapping = draft_token_draft_vocab.clone()
            if hasattr(self.draft_model, 'd2t'):
                draft_token = self.draft_model.d2t[draft_token_draft_vocab]
            else:
                draft_token = draft_token_draft_vocab
            
            draft_tokens_list.append(draft_token)
            
            # Educational output: Show draft step results
            if verbose:
                draft_token_text = self.tokenizer.decode([draft_token[0, 0].item()])
                print(f"\n📍 Draft Step {draft_step + 1}:")
                print(f"   Input seq length: {seq_length}")
                print(f"   Position IDs: {position_ids[0].tolist()}")
                
                # Show hidden state statistics
                hidden_mean = accumulated_hidden[0, -1].mean().item()
                hidden_std = accumulated_hidden[0, -1].std().item()
                output_mean = draft_output_hidden[0, -1].mean().item()
                output_std = draft_output_hidden[0, -1].std().item()
                print(f"   📐 Last g-vector: mean={hidden_mean:.4f}, std={hidden_std:.4f}")
                print(f"   📐 Last a-vector: mean={output_mean:.4f}, std={output_std:.4f}")
                
                # Show logits distribution (top 5 tokens IN DRAFT VOCAB)
                # Note: These are draft vocab IDs, need to map to target vocab for display
                top_logits, top_indices_draft = draft_logits[0, -1].topk(5)
                
                # Map draft vocab IDs to target vocab IDs
                if hasattr(self.draft_model, 'd2t'):
                    top_indices_target = [self.draft_model.d2t[idx.item()].item() for idx in top_indices_draft]
                else:
                    top_indices_target = [idx.item() for idx in top_indices_draft]
                
                top_tokens = [self.tokenizer.decode([idx]) for idx in top_indices_target]
                print(f"   📊 Top 5 predictions (after d2t mapping):")
                for i, (logit, draft_id, target_id, token) in enumerate(zip(
                    top_logits.tolist(), 
                    top_indices_draft.tolist(),
                    top_indices_target,
                    top_tokens
                )):
                    print(f"      {i+1}. draft[{draft_id}] → target[{target_id}] = '{token}' (logit: {logit:.2f})")
                
                # Show what was actually selected
                draft_id_selected = draft_token_before_mapping[0, 0].item()
                target_id_selected = draft_token[0, 0].item()
                print(f"   ✅ Selected: draft[{draft_id_selected}] → target[{target_id_selected}] = '{draft_token_text}'")
            
            # CRITICAL: Cumulative growth (append new positions)
            # Append a-vector for the newly sampled draft token
            prev_hidden_len = accumulated_hidden.shape[1]
            # draft_output_hidden has SAME length as input, we want the LAST position (for sampled token)
            accumulated_hidden = torch.cat([accumulated_hidden, draft_output_hidden[:, -1:, :]], dim=1)
            
            # Append embedding for the newly sampled draft token
            draft_token_embed = self.draft_model.embed_input_ids(draft_token)
            if draft_token_embed.dtype != target_dtype:
                draft_token_embed = draft_token_embed.to(target_dtype)
            accumulated_embeds = torch.cat([accumulated_embeds, draft_token_embed], dim=1)
            
            # Educational output: Show sequence growth
            if verbose:
                new_hidden_len = accumulated_hidden.shape[1]
                print(f"   → g-vectors grew: {prev_hidden_len} → {new_hidden_len}")
                print(f"      Appended: a_{draft_token_text} (draft output for this token)")
                print(f"   → e-vectors grew: {prev_hidden_len} → {new_hidden_len}")
                print(f"      Appended: e_{draft_token_text} (embedding)")
                print(f"   💡 Cumulative growth: both sequences grew by 1")
        
        # Educational output: Final summary
        if verbose:
            print("\n" + "-"*80)
            print("✅ DRAFTING COMPLETE")
            print(f"   Generated {len(draft_tokens_list)} draft tokens")
            print(f"   Sequence grew from {projected_g.shape[1]} → {accumulated_hidden.shape[1]}")
            draft_texts = [self.tokenizer.decode([t[0, 0].item()]) for t in draft_tokens_list]
            print(f"   Draft tokens: {draft_texts}")
            print(f"   💡 Cumulative growth: appended {len(draft_tokens_list)} new a-vectors and embeddings")
            print("="*80 + "\n")
        
        return torch.cat(draft_tokens_list, dim=1)
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        verbose: bool = True,
    ) -> str:
        """
        Generate text using EAGLE3 speculative decoding.
        
        The generation loop alternates between:
        1. Target model: forward pass + sample one token
        2. Draft model: generate multiple candidate tokens
        3. Verification: check which draft tokens match target's predictions
        4. Accept: add consecutive matching tokens to sequence
        
        Args:
            prompt: Input prompt text
            max_new_tokens: Maximum number of tokens to generate
            verbose: Whether to print generation statistics
            
        Returns:
            Generated text
        """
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
            print(f"Generating up to {max_new_tokens} tokens with EAGLE3...\n")
        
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
            
            # Step 2: Draft stage - generate candidate tokens
            # Enable verbose mode for first few iterations to show educational output
            show_draft_detail = verbose and generated_tokens <= 2
            draft_tokens = self.generate_draft_tokens(
                input_ids, hidden_states, next_token, verbose=show_draft_detail
            )
            total_draft_tokens += draft_tokens.shape[1]
            
            # Step 3: Verification stage
            num_accepted, verified_tokens, _ = self.verify_tokens(
                input_ids, draft_tokens, attention_mask
            )
            
            # Debug output
            if verbose and generated_tokens <= 10:
                n_show = min(3, draft_tokens.shape[1])
                draft_text = [self.tokenizer.decode([t.item()]) for t in draft_tokens[0, :n_show]]
                verified_text = [self.tokenizer.decode([t.item()]) for t in verified_tokens[0, :n_show]]
                print(f"  [Debug] Draft: {draft_text}")
                print(f"  [Debug] Verified: {verified_text}")
                print(f"  [Debug] Accepted: {num_accepted}/{draft_tokens.shape[1]}\n")
            
            total_accepted_tokens += num_accepted
            
            # Add accepted tokens
            if num_accepted > 0:
                accepted_tokens = verified_tokens[:, :num_accepted]
                input_ids = torch.cat([input_ids, accepted_tokens], dim=1)
                if attention_mask is not None:
                    attention_mask = torch.cat([
                        attention_mask,
                        torch.ones((1, num_accepted), dtype=attention_mask.dtype, device=self.device)
                    ], dim=1)
                generated_tokens += num_accepted
            
            # Check for EOS token
            if input_ids[0, -1].item() == self.tokenizer.eos_token_id:
                break
            
            if verbose and generated_tokens % 10 == 0:
                print(f"Generated {generated_tokens} tokens...")
        
        # Decode output
        output_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
        
        elapsed_time = time.time() - start_time
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"Generation Statistics:")
            print(f"{'='*80}")
            print(f"Total tokens generated: {generated_tokens}")
            print(f"Total draft tokens: {total_draft_tokens}")
            print(f"Total accepted tokens: {total_accepted_tokens}")
            if total_draft_tokens > 0:
                print(f"Acceptance rate: {total_accepted_tokens/total_draft_tokens*100:.2f}%")
            print(f"Time elapsed: {elapsed_time:.2f}s")
            print(f"Tokens/second: {generated_tokens/elapsed_time:.2f}")
            print(f"Speedup: {(generated_tokens + total_accepted_tokens)/(generated_tokens):.2f}x")
            print(f"{'='*80}\n")
        
        return output_text

