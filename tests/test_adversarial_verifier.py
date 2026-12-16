from tactic_search.lean_client import MockLeanReplClient
from tactic_search.search.verifier import run_adversarial_suite


def test_adversarial_verifier_rejects_all_four_cheats() -> None:
    repl = MockLeanReplClient()
    res = run_adversarial_suite(repl, manifest=None)
    assert res["all_passed"] is True
    for name, case in res["cases"].items():
        assert case["passed"] is True, f"Adversarial case failed: {name} -> {case}"
