#!/usr/bin/env bash
set -euo pipefail

LEAN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${LEAN_DIR}"

echo "1. Scanning TacticBench/*.lean for forbidden sorry / admit / axiom..."
if grep -rnE '(^|[^A-Za-z0-9_])(sorry|admit)([^A-Za-z0-9_]|$)' TacticBench/*.lean; then
  echo "ERROR: Found sorry or admit in corpus files!"
  exit 1
fi
if grep -rnE '^[[:space:]]*axiom[[:space:]]+' TacticBench/*.lean; then
  echo "ERROR: Found custom axiom declaration in corpus files!"
  exit 1
fi

echo "2. Verifying all 120 theorems trace cleanly with only standard axioms..."
lake exe trace_corpus ../data/traced_corpus.jsonl ../data/premise_catalog.jsonl

python3 - <<'PY'
import json
from pathlib import Path

rows = [json.loads(l) for l in Path("../data/traced_corpus.jsonl").read_text().splitlines() if l.strip()]
assert len(rows) == 120, f"Expected 120 theorems, got {len(rows)}"
allowed = {"propext", "Classical.choice", "Quot.sound"}
for r in rows:
    bad = [a for a in r["axioms"] if a not in allowed]
    assert not bad, f"{r['full_name']} uses unapproved axioms: {bad}"
    assert "sorryAx" not in r["kernel_premises"], f"{r['full_name']} leaked sorryAx!"
    assert len(r["steps"]) >= 1, f"{r['full_name']} has 0 steps!"
print(f"Audit OK: {len(rows)} theorems, {sum(len(r['steps']) for r in rows)} traced steps, 0 sorry, 0 custom axioms.")
PY
