"""Audits the split manifest for dependency, temporal, provenance, and near-duplicate leakage."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Set

from .builder import MODULE_ORDER


def tokenize_statement(stmt: str) -> Set[str]:
    return set(re.findall(r"[A-Za-z0-9_]+|[≤≥=+\-*/↔→∧∨∀]", stmt))


def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def audit_manifest(manifest: dict, jaccard_threshold: float = 0.85) -> dict:
    prem_by_name: Dict[str, dict] = {p["full_name"]: p for p in manifest["premises"]}
    theorems: List[dict] = manifest["theorems"]

    reverse_dep_leaks: List[dict] = []
    temporal_leaks: List[dict] = []
    provenance_violations: List[dict] = []
    split_overlap_leaks: List[dict] = []

    train_names = {t["full_name"] for t in theorems if t["split"] == "train"}
    val_names = {t["full_name"] for t in theorems if t["split"] == "val"}
    test_names = {t["full_name"] for t in theorems if t["split"] == "test"}

    if (train_names & val_names) or (train_names & test_names) or (val_names & test_names):
        split_overlap_leaks.append(
            {
                "train_val": sorted(train_names & val_names),
                "train_test": sorted(train_names & test_names),
                "val_test": sorted(val_names & test_names),
            }
        )

    for thm in theorems:
        t_mod_idx = MODULE_ORDER.index(thm["module"])
        t_ts = thm["timestamp"]
        t_order = int(thm.get("order_in_module", 0))
        permitted_set = set(thm["permitted_premises"])
        forbidden_set = set(thm["forbidden_names"])

        # 1. Check permitted P(tau) against dependency & time invariants
        for pname in thm["permitted_premises"]:
            p = prem_by_name.get(pname)
            if p is None:
                continue
            p_mod_idx = MODULE_ORDER.index(p["module"])
            if p_mod_idx > t_mod_idx or (p_mod_idx == t_mod_idx and p["order_in_module"] >= t_order):
                reverse_dep_leaks.append({"theorem": thm["full_name"], "permitted": pname})
            if p["timestamp"] > t_ts:
                temporal_leaks.append({"theorem": thm["full_name"], "permitted": pname, "p_ts": p["timestamp"], "t_ts": t_ts})
            if thm["split"] == "train" and p["split"] != "train":
                split_overlap_leaks.append({"train_theorem": thm["full_name"], "leaked_split_premise": pname})

        # 2. Check actual kernel premises used in ground-truth proof belong inside catalog rules
        for kp in thm["kernel_premises"]:
            if kp in forbidden_set or any(
                f.endswith(".*") and kp.startswith(f[:-1]) for f in forbidden_set
            ):
                provenance_violations.append({"theorem": thm["full_name"], "forbidden_kernel_premise": kp})
            if kp in prem_by_name and kp not in permitted_set:
                reverse_dep_leaks.append({"theorem": thm["full_name"], "unpermitted_kernel_premise": kp})

    # 3. Near-duplicate token-Jaccard check between held-out test and train theorems
    train_tokens = [(t["full_name"], tokenize_statement(t["statement_pp"])) for t in theorems if t["split"] == "train"]
    test_similarities: List[dict] = []
    near_duplicates: List[dict] = []
    for t in [x for x in theorems if x["split"] == "test"]:
        ttoks = tokenize_statement(t["statement_pp"])
        best_sim = 0.0
        best_match = ""
        for tr_name, tr_toks in train_tokens:
            sim = jaccard_similarity(ttoks, tr_toks)
            if sim > best_sim:
                best_sim = sim
                best_match = tr_name
        entry = {"test_theorem": t["full_name"], "closest_train": best_match, "jaccard": round(best_sim, 4)}
        test_similarities.append(entry)
        if best_sim >= jaccard_threshold:
            near_duplicates.append(entry)

    sims = [x["jaccard"] for x in test_similarities]
    passed = not (reverse_dep_leaks or temporal_leaks or provenance_violations or split_overlap_leaks)
    return {
        "audit_passed": passed,
        "reverse_dep_leaks": reverse_dep_leaks,
        "temporal_leaks": temporal_leaks,
        "provenance_violations": provenance_violations,
        "split_overlap_leaks": split_overlap_leaks,
        "near_duplicate_threshold": jaccard_threshold,
        "near_duplicates_count": len(near_duplicates),
        "near_duplicates": near_duplicates,
        "test_vs_train_jaccard_mean": round(sum(sims) / max(len(sims), 1), 4),
        "test_vs_train_jaccard_max": round(max(sims, default=0.0), 4),
        "per_test_similarity": test_similarities,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit split manifest for leakage.")
    parser.add_argument("--manifest", default="splits/split_manifest.json")
    parser.add_argument("--out", default="artifacts/leakage_audit.json")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    report = audit_manifest(manifest)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[leakage_audit] passed={report['audit_passed']} "
        f"reverse_leaks={len(report['reverse_dep_leaks'])} "
        f"temporal_leaks={len(report['temporal_leaks'])} "
        f"provenance_violations={len(report['provenance_violations'])} "
        f"near_dups={report['near_duplicates_count']} "
        f"max_jaccard={report['test_vs_train_jaccard_max']}"
    )
    if not report["audit_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
