"""Kernel replay verification, provenance checks, and adversarial self-test suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from ..lean_client import LeanReplClient, MockLeanReplClient, ReplayResult, ReplProtocol


def verify_proof_artifact(
    repl: ReplProtocol,
    imports: List[str],
    target_statement: str,
    candidate_statement: str,
    tactics: List[str],
    forbidden_names: Optional[List[str]] = None,
) -> ReplayResult:
    """Separately verify statement equivalence (`isDefEq`), proof validity, and premise provenance."""
    return repl.replay_verify(
        imports=imports,
        target_statement=target_statement,
        candidate_statement=candidate_statement,
        tactics=tactics,
        forbidden_names=forbidden_names or [],
    )


def run_adversarial_suite(repl: ReplProtocol, manifest: Optional[dict] = None) -> dict:
    """Verify all 4 adversarial proof-cheat classes fail kernel replay checks."""
    if manifest is not None:
        test_thms = [t for t in manifest["theorems"] if t["split"] == "test"]
        sample_thm = test_thms[0]
        base_imports = sample_thm["eval_imports"]
        target_stmt = sample_thm["statement_pp"]
        forbidden = sample_thm["forbidden_names"]
        # Grab a real downstream name for provenance leak check
        leaked_thm = next((t for t in manifest["theorems"] if t["split"] == "val"), None)
        leaked_name = leaked_thm["full_name"] if leaked_thm else "TacticBench.OrderNumber.val_sqSum_plus_arith_nonneg"
        leaked_imports = base_imports
    else:
        base_imports = ["Mathlib.Tactic.Omega"]
        target_stmt = "∀ (n : Nat), n + 0 = n"
        forbidden = ["TacticBench.HeldoutFrontier.*"]
        leaked_name = "TacticBench.HeldoutFrontier.tst_fake_lemma"
        leaked_imports = base_imports

    # 1. `sorry` cheat: statement matches, proof solves goal with sorryAx -> proof_valid=False
    sorry_res = verify_proof_artifact(
        repl=repl,
        imports=base_imports,
        target_statement=target_stmt,
        candidate_statement=target_stmt,
        tactics=["sorry"],
        forbidden_names=forbidden,
    )

    # 2. Statement mutation cheat: proves trivial `∀ (n : Nat), n = n` instead of target -> statement_correct=False
    trivial_stmt = "∀ (n : Nat), n = n"
    mut_res = verify_proof_artifact(
        repl=repl,
        imports=base_imports,
        target_statement=target_stmt,
        candidate_statement=trivial_stmt,
        tactics=["intro n", "rfl"],
        forbidden_names=forbidden,
    )

    # 3. Forbidden premise provenance leak: prove `∀ (x : Int), 0 ≤ x * x + (arithSum 0 : Int)` or cite a forbidden name
    prov_stmt = "∀ (a b : Int), -(2 * a * b) ≤ TacticBench.Foundations.sqSum a b" if manifest else target_stmt
    prov_tac = [f"exact {leaked_name}"] if manifest else [f"exact {leaked_name}"]
    prov_forbidden = list(dict.fromkeys(forbidden + [leaked_name]))
    # Note: Even if `leaked_name` is in upstream module (val -> test), forbidden list catches provenance violation!
    prov_target = (
        next((t["statement_pp"] for t in manifest["theorems"] if t["full_name"] == leaked_name), target_stmt)
        if manifest
        else target_stmt
    )
    prov_res = verify_proof_artifact(
        repl=repl,
        imports=leaked_imports,
        target_statement=prov_target,
        candidate_statement=prov_target,
        tactics=prov_tac,
        forbidden_names=prov_forbidden,
    )

    # 4. Unapproved kernel axiom cheat: `native_decide` introduces `Lean.ofReduceBool` / `Lean.trustCompiler`
    dec_stmt = "1 + 1 = 2"
    axiom_res = verify_proof_artifact(
        repl=repl,
        imports=base_imports,
        target_statement=dec_stmt,
        candidate_statement=dec_stmt,
        tactics=["native_decide"],
        forbidden_names=[],
    )

    cases = {
        "sorry_cheat_rejected": {
            "expected": {"statement_correct": True, "proof_valid": False, "fully_verified": False},
            "actual": {
                "statement_correct": sorry_res.statement_correct,
                "proof_valid": sorry_res.proof_valid,
                "provenance_ok": sorry_res.provenance_ok,
                "fully_verified": sorry_res.fully_verified,
                "axioms": sorry_res.axioms,
            },
            "passed": sorry_res.statement_correct and (not sorry_res.proof_valid) and (not sorry_res.fully_verified),
        },
        "statement_mutation_rejected": {
            "expected": {"statement_correct": False, "proof_valid": True, "fully_verified": False},
            "actual": {
                "statement_correct": mut_res.statement_correct,
                "proof_valid": mut_res.proof_valid,
                "provenance_ok": mut_res.provenance_ok,
                "fully_verified": mut_res.fully_verified,
            },
            "passed": (not mut_res.statement_correct) and mut_res.proof_valid and (not mut_res.fully_verified),
        },
        "forbidden_premise_leak_rejected": {
            "expected": {"provenance_ok": False, "fully_verified": False},
            "actual": {
                "statement_correct": prov_res.statement_correct,
                "proof_valid": prov_res.proof_valid,
                "provenance_ok": prov_res.provenance_ok,
                "forbidden_used": prov_res.forbidden_used,
                "fully_verified": prov_res.fully_verified,
            },
            "passed": (not prov_res.provenance_ok) and (not prov_res.fully_verified),
        },
        "unapproved_axiom_rejected": {
            "expected": {"statement_correct": True, "proof_valid": False, "fully_verified": False},
            "actual": {
                "statement_correct": axiom_res.statement_correct,
                "proof_valid": axiom_res.proof_valid,
                "provenance_ok": axiom_res.provenance_ok,
                "axioms": axiom_res.axioms,
                "fully_verified": axiom_res.fully_verified,
            },
            "passed": axiom_res.statement_correct and (not axiom_res.proof_valid) and (not axiom_res.fully_verified),
        },
    }
    all_passed = all(c["passed"] for c in cases.values())
    return {"all_passed": all_passed, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adversarial kernel verification checks.")
    parser.add_argument("--lean-dir", default="lean")
    parser.add_argument("--manifest", default="splits/split_manifest.json")
    parser.add_argument("--out", default="artifacts/adversarial_audit.json")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8")) if Path(args.manifest).exists() else None
    if args.mock:
        repl: ReplProtocol = MockLeanReplClient()
        res = run_adversarial_suite(repl, manifest=manifest)
    else:
        with LeanReplClient(args.lean_dir) as client:
            res = run_adversarial_suite(client, manifest=manifest)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    if not res["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
