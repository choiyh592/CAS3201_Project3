"""LLM scoring for few-shot tabular classification.

No text is generated. For each test row we read the next-token logits right
after the assistant header and compare the two answer words (Yes/No or A/B):
score = logit(positive word) - logit(negative word).

The instructions + few-shot examples are the same for every test row of an
experiment cell, so their key/value cache is computed once and re-used for
all test rows (prefix caching). Only the short query row is run per test row.
"""
import copy

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "You are an expert at making predictions from tabular data. Reply with a single word."
SPLIT = "<<<SPLIT>>>"


class LLMScorer:
    def __init__(self, model_id, token_budget=24000, max_batch=32, dtype=None):
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda")
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())
        # float32 gives exact scores; use it whenever the weights fit a 24 GB card
        # next to the KV cache (<= ~4B parameters), otherwise stay in float16.
        if dtype is None:
            dtype = torch.float32 if self.n_params <= 4.5e9 else torch.float16
        self.model.to(dtype)
        self.dtype = dtype
        self.token_budget, self.max_batch = token_budget, max_batch
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"

    def _split_chat(self, prefix, suffix):
        """Render the chat template and cut it where the query row starts."""
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": prefix + SPLIT + suffix}]
        # date_string pins the date Llama's template would otherwise insert.
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            date_string="01 Dec 2026")
        head, tail = text.split(SPLIT)
        return head, tail

    def _answer_ids(self, neg, pos):
        ids = [self.tok.encode(w, add_special_tokens=False)[0] for w in (neg, pos)]
        assert ids[0] != ids[1], "answer words must start with different tokens"
        return ids

    @torch.no_grad()
    def score(self, prefix, suffixes, neg, pos, use_cache=True):
        """Returns logit(pos) - logit(neg) for every suffix (higher = positive)."""
        neg_id, pos_id = self._answer_ids(neg, pos)
        body, head_w = self.model.model, self.model.lm_head.weight
        # Final projection in float32: bf16 logits are too coarse to rank rows.
        w = (head_w[pos_id] - head_w[neg_id]).float()
        head = self._split_chat(prefix, suffixes[0])[0]
        tails = [self._split_chat(prefix, s)[1] for s in suffixes]
        dev = self.model.device
        # The chat template already contains BOS, so never add special tokens.
        head_ids = self.tok(head, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        P = head_ids.shape[1]
        tail_tok = [self.tok(t, add_special_tokens=False).input_ids for t in tails]
        longest = max(len(t) for t in tail_tok)
        bs = max(1, min(self.max_batch, self.token_budget // (P + longest)))

        past = body(head_ids, use_cache=True).past_key_values if use_cache else None
        scores = []
        for s in range(0, len(tail_tok), bs):
            chunk = tail_tok[s:s + bs]
            B, L = len(chunk), max(len(t) for t in chunk)
            ids = torch.full((B, L), self.tok.pad_token_id, dtype=torch.long, device=dev)
            mask = torch.zeros((B, L), dtype=torch.long, device=dev)
            for b, t in enumerate(chunk):
                ids[b, :len(t)] = torch.tensor(t, device=dev)
                mask[b, :len(t)] = 1
            last = mask.sum(1) - 1
            if use_cache:
                cache = copy.deepcopy(past)  # forward() appends to the cache in place
                cache.batch_repeat_interleave(B)
                full_mask = torch.cat([torch.ones((B, P), dtype=torch.long, device=dev), mask], dim=1)
                hid = body(ids, attention_mask=full_mask, past_key_values=cache, use_cache=True).last_hidden_state
            else:
                full_ids = torch.cat([head_ids.expand(B, -1), ids], dim=1)
                full_mask = torch.cat([torch.ones((B, P), dtype=torch.long, device=dev), mask], dim=1)
                hid = body(full_ids, attention_mask=full_mask).last_hidden_state[:, P:]
            scores.append((hid[torch.arange(B, device=dev), last].float() @ w).cpu())
            del hid
        del past
        torch.cuda.empty_cache()
        return torch.cat(scores).numpy(), P

    def unload(self):
        del self.model
        torch.cuda.empty_cache()
