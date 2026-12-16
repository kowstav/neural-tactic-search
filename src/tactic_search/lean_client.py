"""Subprocess JSON-RPC client for the Lean 4 kernel tactic REPL (`ReplMain.lean`)."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol


@dataclass
class StepResult:
    ok: bool
    solved: bool
    goals_pp: str
    goals_count: int
    proof_valid: bool
    provenance_ok: bool
    forbidden_used: List[str] = field(default_factory=list)
    premises_used: List[str] = field(default_factory=list)
    axioms: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class ReplayResult:
    ok: bool
    statement_correct: bool
    solved: bool
    proof_valid: bool
    provenance_ok: bool
    fully_verified: bool
    axioms: List[str] = field(default_factory=list)
    premises_used: List[str] = field(default_factory=list)
    forbidden_used: List[str] = field(default_factory=list)
    error: Optional[str] = None


class ReplProtocol(Protocol):
    def step(
        self,
        imports: List[str],
        statement: str,
        tactics: List[str],
        forbidden_names: Optional[List[str]] = None,
    ) -> StepResult: ...

    def replay_verify(
        self,
        imports: List[str],
        target_statement: str,
        candidate_statement: str,
        tactics: List[str],
        forbidden_names: Optional[List[str]] = None,
    ) -> ReplayResult: ...


class LeanReplClient:
    """Persistent JSON-line subprocess wrapper around `lake exe tactic_repl`."""

    def __init__(self, lean_dir: str | Path, timeout_s: float = 120.0) -> None:
        self.lean_dir = Path(lean_dir)
        self.timeout_s = timeout_s
        self._proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> str:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                ["lake", "exe", "tactic_repl"],
                cwd=str(self.lean_dir),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        resp = self._rpc({"cmd": "ping"})
        if not resp.get("ok"):
            raise RuntimeError(f"Lean REPL failed ping: {resp}")
        return str(resp.get("lean_version", "unknown"))

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def __enter__(self) -> "LeanReplClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _rpc(self, payload: dict) -> dict:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        line = json.dumps(payload, ensure_ascii=False)
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            err_tail = ""
            if self._proc.stderr is not None:
                err_tail = self._proc.stderr.read()
            raise RuntimeError(f"Lean REPL exited unexpectedly: {err_tail}")
        return json.loads(raw)

    def step(
        self,
        imports: List[str],
        statement: str,
        tactics: List[str],
        forbidden_names: Optional[List[str]] = None,
    ) -> StepResult:
        resp = self._rpc(
            {
                "cmd": "step",
                "imports": imports,
                "statement": statement,
                "tactics": tactics,
                "forbidden_names": forbidden_names or [],
            }
        )
        return StepResult(
            ok=bool(resp.get("ok", False)),
            solved=bool(resp.get("solved", False)),
            goals_pp=str(resp.get("goals_pp", "")),
            goals_count=int(resp.get("goals_count", 1)),
            proof_valid=bool(resp.get("proof_valid", False)),
            provenance_ok=bool(resp.get("provenance_ok", True)),
            forbidden_used=list(resp.get("forbidden_used", [])),
            premises_used=list(resp.get("premises_used", [])),
            axioms=list(resp.get("axioms", [])),
            error=resp.get("error"),
        )

    def replay_verify(
        self,
        imports: List[str],
        target_statement: str,
        candidate_statement: str,
        tactics: List[str],
        forbidden_names: Optional[List[str]] = None,
    ) -> ReplayResult:
        resp = self._rpc(
            {
                "cmd": "replay_verify",
                "imports": imports,
                "target_statement": target_statement,
                "candidate_statement": candidate_statement,
                "tactics": tactics,
                "forbidden_names": forbidden_names or [],
            }
        )
        return ReplayResult(
            ok=bool(resp.get("ok", False)),
            statement_correct=bool(resp.get("statement_correct", False)),
            solved=bool(resp.get("solved", False)),
            proof_valid=bool(resp.get("proof_valid", False)),
            provenance_ok=bool(resp.get("provenance_ok", True)),
            fully_verified=bool(resp.get("fully_verified", False)),
            axioms=list(resp.get("axioms", [])),
            premises_used=list(resp.get("premises_used", [])),
            forbidden_used=list(resp.get("forbidden_used", [])),
            error=resp.get("error"),
        )


class MockLeanReplClient:
    """Deterministic local Lean REPL simulator for unit testing without `lake`."""

    def __init__(self, gold_solutions: Optional[Dict[str, List[List[str]]]] = None) -> None:
        self.gold_solutions = gold_solutions or {}
        self.custom_axioms: set[str] = set()

    @staticmethod
    def _matches_forbidden(used: str, forbidden: List[str]) -> bool:
        for pat in forbidden:
            if pat.endswith(".*") and used.startswith(pat[:-1]):
                return True
            if used == pat:
                return True
        return False

    def step(
        self,
        imports: List[str],
        statement: str,
        tactics: List[str],
        forbidden_names: Optional[List[str]] = None,
    ) -> StepResult:
        del imports
        forbidden = forbidden_names or []
        joined = "\n".join(tactics)
        if re.search(r"\b(sorry|admit)\b", joined):
            return StepResult(
                ok=True,
                solved=True,
                goals_pp="no goals",
                goals_count=0,
                proof_valid=False,
                provenance_ok=True,
                axioms=["sorryAx"],
                premises_used=["sorryAx"],
            )

        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_.']*", joined)
        forbidden_hits = sorted({tok for tok in tokens if self._matches_forbidden(tok, forbidden)})
        if any(t.strip() == "native_decide" for t in tactics):
            return StepResult(
                ok=True,
                solved=True,
                goals_pp="no goals",
                goals_count=0,
                proof_valid=False,
                provenance_ok=len(forbidden_hits) == 0,
                forbidden_used=forbidden_hits,
                premises_used=["Lean.ofReduceBool", "Lean.trustCompiler"],
                axioms=["Lean.ofReduceBool", "Lean.trustCompiler"],
            )
        bad_axioms = [tok for tok in tokens if tok in self.custom_axioms or tok.startswith("CheatAxiom")]
        if bad_axioms:
            return StepResult(
                ok=True,
                solved=True,
                goals_pp="no goals",
                goals_count=0,
                proof_valid=False,
                provenance_ok=len(forbidden_hits) == 0,
                forbidden_used=forbidden_hits,
                premises_used=tokens,
                axioms=bad_axioms,
            )

        if any("SYNTAX_ERR" in t or t.strip().endswith("[") for t in tactics):
            return StepResult(
                ok=False,
                solved=False,
                goals_pp="",
                goals_count=1,
                proof_valid=False,
                provenance_ok=True,
                error="Tactic syntax error",
            )

        sols = self.gold_solutions.get(statement, [])
        norm_tacs = [t.strip() for t in tactics]
        for gold in sols:
            if norm_tacs == gold:
                return StepResult(
                    ok=True,
                    solved=True,
                    goals_pp="no goals",
                    goals_count=0,
                    proof_valid=True,
                    provenance_ok=len(forbidden_hits) == 0,
                    forbidden_used=forbidden_hits,
                    premises_used=[t for t in tokens if "." in t or "_" in t],
                    axioms=["propext"],
                )
            if len(norm_tacs) < len(gold) and gold[: len(norm_tacs)] == norm_tacs:
                rem = len(gold) - len(norm_tacs)
                return StepResult(
                    ok=True,
                    solved=False,
                    goals_pp=f"⊢ remaining_subgoal_{rem} ({statement[:60]})",
                    goals_count=1,
                    proof_valid=False,
                    provenance_ok=len(forbidden_hits) == 0,
                    forbidden_used=forbidden_hits,
                )

        if statement.strip() == "∀ (n : Nat), n = n" and norm_tacs == ["intro n", "rfl"]:
            return StepResult(
                ok=True,
                solved=True,
                goals_pp="no goals",
                goals_count=0,
                proof_valid=True,
                provenance_ok=len(forbidden_hits) == 0,
                forbidden_used=forbidden_hits,
                axioms=[],
            )

        if norm_tacs == ["omega"] and "Prop" not in statement and "True" in statement:
            return StepResult(
                ok=True,
                solved=True,
                goals_pp="no goals",
                goals_count=0,
                proof_valid=True,
                provenance_ok=len(forbidden_hits) == 0,
                forbidden_used=forbidden_hits,
                axioms=[],
            )

        return StepResult(
            ok=False,
            solved=False,
            goals_pp=f"⊢ {statement}",
            goals_count=1,
            proof_valid=False,
            provenance_ok=len(forbidden_hits) == 0,
            forbidden_used=forbidden_hits,
            error="tactic failed",
        )

    def replay_verify(
        self,
        imports: List[str],
        target_statement: str,
        candidate_statement: str,
        tactics: List[str],
        forbidden_names: Optional[List[str]] = None,
    ) -> ReplayResult:
        stmt_ok = target_statement.strip() == candidate_statement.strip()
        sr = self.step(imports, candidate_statement, tactics, forbidden_names=forbidden_names)
        fully = stmt_ok and sr.solved and sr.proof_valid and sr.provenance_ok
        return ReplayResult(
            ok=True,
            statement_correct=stmt_ok,
            solved=sr.solved,
            proof_valid=sr.proof_valid,
            provenance_ok=sr.provenance_ok,
            fully_verified=fully,
            axioms=sr.axioms,
            premises_used=sr.premises_used,
            forbidden_used=sr.forbidden_used,
            error=sr.error,
        )
