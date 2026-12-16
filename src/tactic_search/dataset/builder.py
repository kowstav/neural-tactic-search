"""Builds the permissioned theorem/premise dataset & dependency/time-aware split manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

MODULE_ORDER = [
    "TacticBench.Foundations",
    "TacticBench.NatArith",
    "TacticBench.ListTheory",
    "TacticBench.AlgebraCore",
    "TacticBench.OrderNumber",
    "TacticBench.HeldoutFrontier",
]

MODULE_TIMESTAMPS = {
    "TacticBench.Foundations": "2025-01-10",
    "TacticBench.NatArith": "2025-02-14",
    "TacticBench.ListTheory": "2025-03-20",
    "TacticBench.AlgebraCore": "2025-05-05",
    "TacticBench.OrderNumber": "2025-07-18",
    "TacticBench.HeldoutFrontier": "2025-10-01",
}

MODULE_SPLITS = {
    "TacticBench.Foundations": "train",
    "TacticBench.NatArith": "train",
    "TacticBench.ListTheory": "train",
    "TacticBench.AlgebraCore": "train",
    "TacticBench.OrderNumber": "val",
    "TacticBench.HeldoutFrontier": "test",
}

MATHLIB_TACTIC_IMPORTS = [
    "Mathlib.Tactic.Omega",
    "Mathlib.Tactic.Ring",
    "Mathlib.Tactic.Linarith",
    "Mathlib.Tactic.NormNum",
]


@dataclass
class PremiseEntry:
    full_name: str
    short_name: str
    module: str
    timestamp: str
    split: str
    order_in_module: int
    statement_pp: str
    kind: str = "theorem"


@dataclass
class TheoremRecord:
    full_name: str
    short_name: str
    module: str
    timestamp: str
    split: str
    order_in_module: int
    statement_pp: str
    tactics: List[str]
    steps: List[dict]
    kernel_premises: List[str]
    axioms: List[str]
    eval_imports: List[str] = field(default_factory=list)
    permitted_premises: List[str] = field(default_factory=list)
    forbidden_names: List[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compute_permission_sets(
    thm: dict,
    catalog: List[PremiseEntry],
) -> Tuple[List[str], List[str], List[str]]:
    """Compute strictly dependency- and time-aware permitted P(tau) & forbidden F(tau)."""
    mod = thm["module"]
    ts = thm["timestamp"]
    order = int(thm.get("order_in_module", 0))
    mod_idx = MODULE_ORDER.index(mod)
    split = thm["split"]

    # During held-out val/test evaluation, strictly import ONLY upstream modules
    # (never import the target evaluation module or anything downstream).
    if split in ("val", "test"):
        upstream_mods = MODULE_ORDER[:mod_idx]
    else:
        # Train modules may use earlier theorems within the same module via earlier order,
        # or strictly upstream modules; for isolated single-theorem replay we import up to mod.
        upstream_mods = MODULE_ORDER[: mod_idx + 1]

    eval_imports = MATHLIB_TACTIC_IMPORTS + upstream_mods

    permitted: List[str] = []
    forbidden: List[str] = [thm["full_name"]]
    for cand in catalog:
        c_idx = MODULE_ORDER.index(cand.module)
        if c_idx < mod_idx and cand.timestamp <= ts:
            permitted.append(cand.full_name)
        elif split == "train" and c_idx == mod_idx and cand.order_in_module < order:
            permitted.append(cand.full_name)
        else:
            forbidden.append(cand.full_name)

    # Also add module-level wildcard bans for val/test modules when evaluating downstream
    for later_mod in MODULE_ORDER[mod_idx:]:
        forbidden.append(f"{later_mod}.*")

    # Deduplicate preserving order
    return eval_imports, list(dict.fromkeys(permitted)), list(dict.fromkeys(forbidden))


def build_split_manifest(
    corpus_path: Path,
    premise_catalog_path: Path,
    out_manifest_path: Path,
) -> dict:
    raw_theorems = load_jsonl(corpus_path)
    raw_premises = load_jsonl(premise_catalog_path)
    catalog = [PremiseEntry(**p) for p in raw_premises]

    enriched: List[dict] = []
    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    step_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for thm in raw_theorems:
        eval_imports, permitted, forbidden = compute_permission_sets(thm, catalog)
        rec = TheoremRecord(
            full_name=thm["full_name"],
            short_name=thm["short_name"],
            module=thm["module"],
            timestamp=thm["timestamp"],
            split=thm["split"],
            order_in_module=int(thm.get("order_in_module", 0)),
            statement_pp=thm["statement_pp"],
            tactics=list(thm["tactics"]),
            steps=list(thm["steps"]),
            kernel_premises=list(thm["kernel_premises"]),
            axioms=list(thm["axioms"]),
            eval_imports=eval_imports,
            permitted_premises=permitted,
            forbidden_names=forbidden,
        )
        enriched.append(asdict(rec))
        split_counts[rec.split] = split_counts.get(rec.split, 0) + 1
        step_counts[rec.split] = step_counts.get(rec.split, 0) + len(rec.steps)

    manifest = {
        "schema_version": "1.0",
        "module_order": MODULE_ORDER,
        "module_timestamps": MODULE_TIMESTAMPS,
        "module_splits": MODULE_SPLITS,
        "source_checksums": {
            "traced_corpus_sha256": sha256_file(corpus_path),
            "premise_catalog_sha256": sha256_file(premise_catalog_path),
        },
        "split_counts": split_counts,
        "step_counts": step_counts,
        "theorems": enriched,
        "premises": [asdict(p) for p in catalog],
    }
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build permissioned split manifest from traced Lean corpus.")
    parser.add_argument("--corpus", default="data/traced_corpus.jsonl")
    parser.add_argument("--premises", default="data/premise_catalog.jsonl")
    parser.add_argument("--out", default="splits/split_manifest.json")
    args = parser.parse_args()

    manifest = build_split_manifest(Path(args.corpus), Path(args.premises), Path(args.out))
    print(
        f"[dataset_builder] Built manifest -> {args.out}: "
        f"theorems={manifest['split_counts']} steps={manifest['step_counts']}"
    )


if __name__ == "__main__":
    main()
