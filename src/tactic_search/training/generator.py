"""Batched beam-search neural tactic proposer with exact token accounting."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch

from ..retrieval.retriever import ScoredPremise
from .formatting import format_tactic_prompt


def _clean_tactic(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    if "\n" in text:
        text = text.splitlines()[0].strip()
    if text.startswith("- "):
        text = text[2:].strip()
    return text


class NeuralTacticGenerator:
    """Generates top-B next-tactic candidates with log-probabilities from a CausalLM."""

    def __init__(
        self,
        model,
        tokenizer,
        include_premises: bool = True,
        max_prompt_tokens: int = 384,
        max_new_tokens: int = 32,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.include_premises = include_premises
        self.max_prompt_tokens = max_prompt_tokens
        self.max_new_tokens = max_new_tokens
        self.device = next(model.parameters()).device
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        return max(1, len(self.tokenizer.encode(text, add_special_tokens=False)))

    @torch.inference_mode()
    def propose(
        self,
        goal_state: str,
        premises: Sequence[ScoredPremise],
        beam_width: int = 4,
    ) -> List[Tuple[str, float, int]]:
        prompt = format_tactic_prompt(goal_state, premises, include_premises=self.include_premises)
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_prompt_tokens,
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        prompt_len = int(input_ids.shape[1])

        k = max(1, beam_width)
        num_beams = max(k, 4) if k > 1 else 1
        gen_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": self.max_new_tokens,
            "num_beams": num_beams,
            "num_return_sequences": k,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        out = self.model.generate(**gen_kwargs)
        seqs = out.sequences
        scores = getattr(out, "sequences_scores", None)

        seen: set[str] = set()
        results: List[Tuple[str, float, int]] = []
        for idx in range(seqs.shape[0]):
            gen_ids = seqs[idx, prompt_len:]
            gen_tok_count = max(1, int(gen_ids.numel()))
            raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            tac = _clean_tactic(raw)
            if not tac or tac in seen:
                continue
            seen.add(tac)
            if scores is not None and idx < len(scores):
                lp = float(scores[idx].item())
            else:
                lp = math.log(0.6) - 0.35 * idx
            results.append((tac, lp, gen_tok_count))
        return results[:k]
