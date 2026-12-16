"""Hybrid BM25 + PyTorch dual-encoder premise retriever strictly masked to P(tau)."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def subtoken_tokenize(text: str) -> List[str]:
    """Tokenize identifiers (camelCase + snake_case) and Lean math operators."""
    raw = re.findall(r"[A-Za-z0-9]+|[≤≥=+\-*/↔→∧∨∀%]", text)
    out: List[str] = []
    for tok in raw:
        out.append(tok.lower())
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+", tok)
        if len(parts) > 1:
            out.extend(p.lower() for p in parts)
    return out


def _hash_bow(tokens: Sequence[str], dim: int = 512) -> torch.Tensor:
    vec = torch.zeros(dim, dtype=torch.float32)
    for t in tokens:
        h = int(hashlib.blake2b(t.encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = vec.norm(p=2)
    if norm > 0:
        vec = vec / norm
    return vec


class DensePremiseEncoder(nn.Module):
    """Lightweight symmetric dual-encoder mapping hashed BoW features to normalized embeddings."""

    def __init__(self, input_dim: int = 512, proj_dim: int = 64) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.proj = nn.Linear(input_dim, proj_dim, bias=False)
        with torch.no_grad():
            eye_k = min(input_dim, proj_dim)
            self.proj.weight.zero_()
            self.proj.weight[:eye_k, :eye_k].copy_(torch.eye(eye_k))

    def encode_texts(self, texts: Sequence[str], device: Optional[torch.device] = None) -> torch.Tensor:
        bows = torch.stack([_hash_bow(subtoken_tokenize(t), self.input_dim) for t in texts], dim=0)
        if device is not None:
            bows = bows.to(device)
        z = F.normalize(self.proj(bows), p=2, dim=-1)
        return z


@dataclass
class ScoredPremise:
    full_name: str
    short_name: str
    statement_pp: str
    score: float
    bm25_score: float
    dense_score: float


class HybridPremiseRetriever:
    """BM25 + optional PyTorch dense bi-encoder strictly filtered to permitted premises."""

    def __init__(
        self,
        premises: Sequence[dict],
        alpha_bm25: float = 0.65,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.alpha_bm25 = alpha_bm25
        self.k1 = k1
        self.b = b
        self.premises: Dict[str, dict] = {p["full_name"]: p for p in premises}
        self._doc_tokens: Dict[str, List[str]] = {}
        self._doc_tf: Dict[str, Counter[str]] = {}
        self._df: Counter[str] = Counter()

        for pname, p in self.premises.items():
            doc_str = f"{p['full_name']} {p['short_name']} {p['statement_pp']}"
            toks = subtoken_tokenize(doc_str)
            self._doc_tokens[pname] = toks
            tf = Counter(toks)
            self._doc_tf[pname] = tf
            for term in tf:
                self._df[term] += 1

        n_docs = max(len(self.premises), 1)
        self._avgdl = sum(len(v) for v in self._doc_tokens.values()) / n_docs
        self._idf: Dict[str, float] = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) for term, df in self._df.items()
        }

        self.encoder = DensePremiseEncoder()
        self._premise_order: List[str] = list(self.premises.keys())
        self._premise_embs: Optional[torch.Tensor] = None
        self._premise_idx: Dict[str, int] = {name: i for i, name in enumerate(self._premise_order)}
        self._refresh_premise_index()

    def _refresh_premise_index(self) -> None:
        if not self._premise_order:
            self._premise_embs = None
            return
        texts = [
            f"{self.premises[n]['short_name']} {self.premises[n]['statement_pp']}"
            for n in self._premise_order
        ]
        with torch.no_grad():
            self._premise_embs = self.encoder.encode_texts(texts)

    def fit_dense_encoder(
        self,
        train_theorems: Sequence[dict],
        epochs: int = 25,
        lr: float = 2e-2,
        seed: int = 42,
    ) -> float:
        """Train contrastive projection strictly on train-split (goal, used_premise) pairs."""
        pairs: List[Tuple[str, str]] = []
        for thm in train_theorems:
            if thm["split"] != "train":
                continue
            permitted = set(thm["permitted_premises"])
            pos = [kp for kp in thm["kernel_premises"] if kp in permitted and kp in self.premises]
            if not pos:
                continue
            goal = thm["steps"][0]["goal_before"] if thm["steps"] else thm["statement_pp"]
            for p in pos:
                pairs.append((goal, p))

        if len(pairs) < 4:
            return 0.0

        torch.manual_seed(seed)
        opt = torch.optim.AdamW(self.encoder.parameters(), lr=lr, weight_decay=1e-4)
        goals = [g for g, _ in pairs]
        prems = [
            f"{self.premises[p]['short_name']} {self.premises[p]['statement_pp']}" for _, p in pairs
        ]
        g_bows = torch.stack([_hash_bow(subtoken_tokenize(g), self.encoder.input_dim) for g in goals])
        p_bows = torch.stack([_hash_bow(subtoken_tokenize(p), self.encoder.input_dim) for p in prems])
        labels = torch.arange(len(pairs), dtype=torch.long)

        last_loss = 0.0
        self.encoder.train()
        for _ in range(epochs):
            opt.zero_grad()
            gz = F.normalize(self.encoder.proj(g_bows), p=2, dim=-1)
            pz = F.normalize(self.encoder.proj(p_bows), p=2, dim=-1)
            logits = (gz @ pz.t()) * 12.0
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        self.encoder.eval()
        self._refresh_premise_index()
        return last_loss

    def _bm25_score(self, q_tokens: Sequence[str], pname: str) -> float:
        tf = self._doc_tf[pname]
        dl = len(self._doc_tokens[pname])
        denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1.0)))
        score = 0.0
        for qt in q_tokens:
            f = tf.get(qt, 0)
            if f > 0:
                idf = self._idf.get(qt, 0.0)
                score += idf * (f * (self.k1 + 1.0)) / (f + denom_norm)
        return score

    def retrieve(
        self,
        goal_state: str,
        permitted_premises: Sequence[str],
        top_k: int = 8,
    ) -> List[ScoredPremise]:
        """Return top-k premises strictly chosen from `permitted_premises`."""
        allowed = [p for p in permitted_premises if p in self.premises]
        if not allowed or top_k <= 0:
            return []

        q_toks = subtoken_tokenize(goal_state)
        bm25_raw = [self._bm25_score(q_toks, p) for p in allowed]
        bm25_max = max(bm25_raw) if bm25_raw else 1.0
        bm25_norm = [s / bm25_max if bm25_max > 0 else 0.0 for s in bm25_raw]

        dense_scores = [0.0] * len(allowed)
        if self._premise_embs is not None:
            with torch.no_grad():
                q_emb = self.encoder.encode_texts([goal_state])[0]
                idxs = torch.tensor([self._premise_idx[p] for p in allowed], dtype=torch.long)
                cand_embs = self._premise_embs[idxs]
                dense_scores = (cand_embs @ q_emb).tolist()

        scored: List[ScoredPremise] = []
        for idx, pname in enumerate(allowed):
            p = self.premises[pname]
            combo = self.alpha_bm25 * bm25_norm[idx] + (1.0 - self.alpha_bm25) * max(dense_scores[idx], 0.0)
            scored.append(
                ScoredPremise(
                    full_name=pname,
                    short_name=p["short_name"],
                    statement_pp=p["statement_pp"],
                    score=round(combo, 6),
                    bm25_score=round(bm25_norm[idx], 6),
                    dense_score=round(dense_scores[idx], 6),
                )
            )
        scored.sort(key=lambda x: (-x.score, x.full_name))
        return scored[:top_k]

    def evaluate_recall(self, theorems: Sequence[dict], ks: Sequence[int] = (1, 5, 10)) -> dict:
        max_k = max(ks)
        totals = {k: 0 for k in ks}
        mrr_sum = 0.0
        evaluated = 0
        for thm in theorems:
            permitted = thm["permitted_premises"]
            gold = {p for p in thm["kernel_premises"] if p in self.premises and p in permitted}
            if not gold:
                continue
            evaluated += 1
            goal = thm["steps"][0]["goal_before"] if thm["steps"] else thm["statement_pp"]
            preds = self.retrieve(goal, permitted, top_k=max_k)
            pred_names = [x.full_name for x in preds]
            for k in ks:
                if any(p in gold for p in pred_names[:k]):
                    totals[k] += 1
            for rank, pname in enumerate(pred_names, start=1):
                if pname in gold:
                    mrr_sum += 1.0 / rank
                    break
        return {
            "evaluated_theorems": evaluated,
            "mrr": round(mrr_sum / max(evaluated, 1), 4),
            **{f"recall@{k}": round(totals[k] / max(evaluated, 1), 4) for k in ks},
        }
