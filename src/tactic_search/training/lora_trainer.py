"""PyTorch + PEFT LoRA SFT and verifier-filtered expert iteration trainer."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ..lean_client import ReplProtocol
from ..retrieval.retriever import HybridPremiseRetriever
from ..search.best_first import BestFirstSearcher, SearchBudget
from .formatting import build_sft_examples, format_tactic_prompt
from .generator import NeuralTacticGenerator


@dataclass
class TrainConfig:
    model_id: str = "Qwen/Qwen2.5-Coder-0.5B"
    epochs: int = 3
    batch_size: int = 4
    lr: float = 3e-4
    max_seq_len: int = 704
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    seed: int = 42
    tiny_ci: bool = False


class _TacticDataset(Dataset):
    def __init__(self, examples: Sequence[dict], tokenizer, max_seq_len: int = 448) -> None:
        self.samples: List[Tuple[torch.Tensor, torch.Tensor]] = []
        eos = tokenizer.eos_token or ""
        for ex in examples:
            p_ids = tokenizer.encode(ex["prompt"], add_special_tokens=False)
            t_ids = tokenizer.encode(ex["target"] + eos, add_special_tokens=False)
            if not t_ids:
                continue
            max_p = max(16, max_seq_len - len(t_ids))
            if len(p_ids) > max_p:
                p_ids = p_ids[-max_p:]
            ids = p_ids + t_ids
            labels = ([-100] * len(p_ids)) + t_ids
            self.samples.append(
                (torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long))
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


def _collate_fn(pad_id: int):
    def _collate(batch):
        max_len = max(x[0].shape[0] for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, (ids, lbl) in enumerate(batch):
            n = ids.shape[0]
            input_ids[i, :n] = ids
            attention_mask[i, :n] = 1
            labels[i, :n] = lbl
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return _collate


def _bytes_to_unicode_map() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(x) for x in cs]))


def _build_tiny_ci_model_and_tokenizer(save_vocab_dir: Optional[Path] = None):
    """Build a tiny deterministic byte-level GPT-2 model for CPU CI testing."""
    del save_vocab_dir
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    idx = 3
    for tok in _bytes_to_unicode_map().values():
        if tok not in vocab:
            vocab[tok] = idx
            idx += 1

    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=len(vocab) + 8,
        n_positions=512,
        n_embd=64,
        n_layer=2,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = GPT2LMHeadModel(cfg)
    return model, tokenizer


def load_base_and_tokenizer(
    model_id: str,
    device: str = "cuda",
    tiny_ci: bool = False,
):
    if tiny_ci or model_id == "tiny-ci":
        model, tokenizer = _build_tiny_ci_model_and_tokenizer()
        return model.to(device), tokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    return model, tokenizer


def _lora_target_modules(model) -> List[str]:
    mtype = getattr(getattr(model, "config", None), "model_type", "")
    if mtype == "gpt2":
        return ["c_attn", "c_proj"]
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def train_lora_adapter(
    examples: Sequence[dict],
    out_dir: Path,
    cfg: TrainConfig,
    device: str = "cuda",
    base_model_and_tok: Optional[tuple] = None,
) -> dict:
    """Fine-tune a fresh PEFT LoRA adapter on `(prompt, target)` tactic transitions."""
    torch.manual_seed(cfg.seed)
    t0 = time.perf_counter()

    if base_model_and_tok is not None:
        model, tokenizer = base_model_and_tok
    else:
        model, tokenizer = load_base_and_tokenizer(cfg.model_id, device=device, tiny_ci=cfg.tiny_ci)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=_lora_target_modules(model),
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()

    ds = _TacticDataset(examples, tokenizer, max_seq_len=cfg.max_seq_len)
    if len(ds) == 0:
        raise ValueError("No non-empty training examples provided to train_lora_adapter")
    loader = DataLoader(
        ds,
        batch_size=min(cfg.batch_size, len(ds)),
        shuffle=True,
        collate_fn=_collate_fn(tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=0.01,
    )

    losses: List[float] = []
    for _ in range(cfg.epochs):
        ep_loss = 0.0
        steps = 0
        for batch in loader:
            optimizer.zero_grad()
            batch = {k: v.to(peft_model.device) for k, v in batch.items()}
            out = peft_model(**batch)
            loss = out.loss
            # Guard FP16 stability by clamping/stepping cleanly
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                optimizer.step()
                ep_loss += float(loss.item())
            steps += 1
        losses.append(round(ep_loss / max(steps, 1), 4))

    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Detach PEFT wrapper cleanly if base model is reused, or unload
    if hasattr(peft_model, "unload"):
        try:
            peft_model.unload()
        except Exception:
            pass

    wall_s = round(time.perf_counter() - t0, 3)
    return {
        "num_examples": len(ds),
        "epochs": cfg.epochs,
        "epoch_losses": losses,
        "train_wall_s": wall_s,
        "adapter_dir": str(out_dir),
    }


def load_peft_generator(
    adapter_dir: Path,
    base_model_id: str,
    device: str = "cuda",
    tiny_ci: bool = False,
    include_premises: bool = True,
) -> NeuralTacticGenerator:
    """Load base model + trained LoRA adapter into a NeuralTacticGenerator."""
    if tiny_ci or base_model_id == "tiny-ci":
        base_model, _ = _build_tiny_ci_model_and_tokenizer()
        base_model = base_model.to(device)
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    else:
        base_model, tokenizer = load_base_and_tokenizer(base_model_id, device=device, tiny_ci=False)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
    return NeuralTacticGenerator(peft_model, tokenizer, include_premises=include_premises)


def collect_verifier_filtered_traces(
    train_theorems: Sequence[dict],
    repl: ReplProtocol,
    retriever: HybridPremiseRetriever,
    generator: NeuralTacticGenerator,
    budget: SearchBudget,
    max_theorems: Optional[int] = None,
) -> Tuple[List[dict], dict]:
    """Run search on train theorems and keep ONLY Lean-kernel-verified proof transitions."""
    searcher = BestFirstSearcher(
        repl=repl,
        retriever=retriever,
        propose_fn=generator.propose,
        budget=budget,
    )
    candidates = [t for t in train_theorems if t["split"] == "train"]
    if max_theorems is not None:
        candidates = candidates[:max_theorems]

    verified_examples: List[dict] = []
    solved_count = 0
    for idx, thm in enumerate(candidates, 1):
        res = searcher.search_theorem(thm)
        if res.solved and res.fully_verified and res.statement_correct and res.proof_valid and res.provenance_ok:
            solved_count += 1
            permitted = thm["permitted_premises"]
            for step in res.trace:
                retrieved = retriever.retrieve(step["goal_before"], permitted, top_k=budget.top_k_premises)
                prompt = format_tactic_prompt(step["goal_before"], retrieved, include_premises=True)
                verified_examples.append(
                    {
                        "full_name": thm["full_name"],
                        "prompt": prompt,
                        "target": step["tactic"],
                        "retrieved_premises": [p.full_name for p in retrieved],
                        "source": "verifier_filtered_search",
                    }
                )
        if idx % 10 == 0 or idx == len(candidates):
            print(
                f"[vf-collect] [{idx}/{len(candidates)}] solved={solved_count} examples={len(verified_examples)}",
                flush=True,
            )

    stats = {
        "train_searched": len(candidates),
        "train_solved_verified": solved_count,
        "collected_transitions": len(verified_examples),
    }
    return verified_examples, stats
