"""End-to-end training, proof-search evaluation, and ablation suite under identical budgets."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from transformers import AutoTokenizer

from ..lean_client import LeanReplClient, MockLeanReplClient, ReplProtocol
from ..retrieval.baseline import RetrievalOnlyGenerator
from ..retrieval.retriever import HybridPremiseRetriever
from ..search.best_first import BestFirstSearcher, SearchBudget, SearchResult
from ..search.verifier import run_adversarial_suite
from ..training.formatting import build_sft_examples
from ..training.generator import NeuralTacticGenerator
from ..training.lora_trainer import (
    TrainConfig,
    collect_verifier_filtered_traces,
    load_base_and_tokenizer,
    load_peft_generator,
    train_lora_adapter,
)


def summarize_results(variant: str, results: Sequence[SearchResult], train_wall_s: float = 0.0) -> dict:
    n = len(results)
    solved = [r for r in results if r.fully_verified]
    failures: Dict[str, int] = {}
    for r in results:
        if not r.fully_verified:
            failures[r.failure_mode] = failures.get(r.failure_mode, 0) + 1

    toks_solved = [r.tokens_used for r in solved]
    return {
        "variant": variant,
        "total_theorems": n,
        "solved_count": len(solved),
        "solve_rate_pct": round((len(solved) * 100.0) / max(n, 1), 2),
        "mean_attempts": round(sum(r.attempts for r in results) / max(n, 1), 2),
        "mean_expansions": round(sum(r.expansions for r in results) / max(n, 1), 2),
        "mean_tokens_all": round(sum(r.tokens_used for r in results) / max(n, 1), 1),
        "mean_tokens_per_solved_proof": round(sum(toks_solved) / len(toks_solved), 1) if toks_solved else None,
        "eval_wall_s": round(sum(r.wall_time_s for r in results), 2),
        "train_wall_s": round(train_wall_s, 2),
        "total_compute_s": round(train_wall_s + sum(r.wall_time_s for r in results), 2),
        "failure_modes": failures,
    }


def evaluate_variant(
    variant: str,
    theorems: Sequence[dict],
    repl: ReplProtocol,
    retriever: HybridPremiseRetriever,
    propose_fn,
    budget: SearchBudget,
    traces_out: Optional[Path] = None,
    train_wall_s: float = 0.0,
) -> dict:
    searcher = BestFirstSearcher(repl=repl, retriever=retriever, propose_fn=propose_fn, budget=budget)
    results: List[SearchResult] = []
    n_total = len(theorems)
    for idx, thm in enumerate(theorems, 1):
        res = searcher.search_theorem(thm)
        results.append(res)
        err_note = f" err={res.last_error!r}" if (not res.fully_verified and res.expansions <= 1 and res.last_error) else ""
        print(
            f"[eval:{variant}] [{idx}/{n_total}] {thm['short_name']}: "
            f"solved={res.fully_verified} mode={res.failure_mode} "
            f"att={res.attempts} exp={res.expansions} tok={res.tokens_used} t={res.wall_time_s}s{err_note}",
            flush=True,
        )

    if traces_out is not None:
        traces_out.parent.mkdir(parents=True, exist_ok=True)
        traces_out.write_text(
            "\n".join(json.dumps(asdict(r), ensure_ascii=False) for r in results) + "\n",
            encoding="utf-8",
        )
    return summarize_results(variant, results, train_wall_s=train_wall_s)


def run_full_benchmark(
    manifest_path: Path,
    lean_dir: Path,
    out_dir: Path,
    checkpoints_dir: Path,
    variants: Sequence[str],
    model_id: str = "Qwen/Qwen2.5-Coder-0.5B",
    device: str = "cpu",
    max_tokens: int = 512,
    max_time_s: float = 15.0,
    max_expansions: int = 48,
    beam_width: int = 4,
    epochs: int = 3,
    tiny_ci: bool = False,
    use_mock: bool = False,
    run_ablations: bool = False,
) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    theorems = manifest["theorems"]
    train_thms = [t for t in theorems if t["split"] == "train"]
    val_thms = [t for t in theorems if t["split"] == "val"]
    test_thms = [t for t in theorems if t["split"] == "test"]

    retriever = HybridPremiseRetriever(manifest["premises"])
    fit_loss = retriever.fit_dense_encoder(train_thms, epochs=25)
    retrieval_val = retriever.evaluate_recall(val_thms)
    retrieval_test = retriever.evaluate_recall(test_thms)

    budget = SearchBudget(
        max_tokens=max_tokens,
        max_time_s=max_time_s,
        max_expansions=max_expansions,
        beam_width=beam_width,
        max_depth=8,
        top_k_premises=8,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    shared_tok = None
    if any(v in variants for v in ("base-zero-shot", "sft-lora", "vf-search-lora")):
        if tiny_ci or model_id == "tiny-ci":
            _, shared_tok = load_base_and_tokenizer(model_id, device=device, tiny_ci=tiny_ci)
        else:
            shared_tok = AutoTokenizer.from_pretrained(model_id)
            if shared_tok.pad_token_id is None:
                shared_tok.pad_token = shared_tok.eos_token

    count_tokens_fn = (
        (lambda s: max(1, len(shared_tok.encode(s, add_special_tokens=False))))
        if shared_tok is not None
        else None
    )

    if use_mock:
        gold_map = {t["statement_pp"]: [t["tactics"]] for t in theorems}
        repl_ctx: ReplProtocol = MockLeanReplClient(gold_solutions=gold_map)
        should_close = False
    else:
        repl_ctx = LeanReplClient(lean_dir)
        repl_ctx.start()
        should_close = True

    val_rows: List[dict] = []
    test_rows: List[dict] = []
    ablation_rows: List[dict] = []
    train_logs: dict = {}

    try:
        if "retrieval-only" in variants:
            ret_gen = RetrievalOnlyGenerator(count_tokens_fn=count_tokens_fn)
            val_rows.append(
                evaluate_variant(
                    "retrieval-only", val_thms, repl_ctx, retriever, ret_gen.propose, budget,
                    traces_out=out_dir / "traces_val_retrieval_only.jsonl",
                )
            )
            test_rows.append(
                evaluate_variant(
                    "retrieval-only", test_thms, repl_ctx, retriever, ret_gen.propose, budget,
                    traces_out=out_dir / "traces_test_retrieval_only.jsonl",
                )
            )

        if "base-zero-shot" in variants:
            base_m, base_tok = load_base_and_tokenizer(model_id, device=device, tiny_ci=tiny_ci)
            base_gen = NeuralTacticGenerator(base_m, base_tok, include_premises=True)
            val_rows.append(
                evaluate_variant(
                    "base-zero-shot", val_thms, repl_ctx, retriever, base_gen.propose, budget,
                    traces_out=out_dir / "traces_val_base_zero_shot.jsonl",
                )
            )
            test_rows.append(
                evaluate_variant(
                    "base-zero-shot", test_thms, repl_ctx, retriever, base_gen.propose, budget,
                    traces_out=out_dir / "traces_test_base_zero_shot.jsonl",
                )
            )
            del base_m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        sft_dir = checkpoints_dir / "sft-lora"
        if "sft-lora" in variants or "vf-search-lora" in variants:
            sft_examples = build_sft_examples(train_thms, retriever, top_k_premises=8, include_premises=True)
            cfg = TrainConfig(model_id=model_id, epochs=epochs, batch_size=4, lr=3e-4, tiny_ci=tiny_ci)
            sft_info = train_lora_adapter(sft_examples, sft_dir, cfg, device=device)
            train_logs["sft_lora"] = sft_info
            sft_gen = load_peft_generator(sft_dir, model_id, device=device, tiny_ci=tiny_ci, include_premises=True)

            if "sft-lora" in variants:
                val_rows.append(
                    evaluate_variant(
                        "sft-lora", val_thms, repl_ctx, retriever, sft_gen.propose, budget,
                        traces_out=out_dir / "traces_val_sft_lora.jsonl",
                        train_wall_s=sft_info["train_wall_s"],
                    )
                )
                test_rows.append(
                    evaluate_variant(
                        "sft-lora", test_thms, repl_ctx, retriever, sft_gen.propose, budget,
                        traces_out=out_dir / "traces_test_sft_lora.jsonl",
                        train_wall_s=sft_info["train_wall_s"],
                    )
                )

            if "vf-search-lora" in variants:
                vf_examples, vf_collect_stats = collect_verifier_filtered_traces(
                    train_thms,
                    repl=repl_ctx,
                    retriever=retriever,
                    generator=sft_gen,
                    budget=SearchBudget(max_tokens=256, max_time_s=8.0, max_expansions=24, beam_width=4),
                    max_theorems=40 if tiny_ci else None,
                )
                train_logs["vf_collection"] = vf_collect_stats
                del sft_gen
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                combined = list(sft_examples) + list(vf_examples)
                vf_dir = checkpoints_dir / "vf-search-lora"
                vf_info = train_lora_adapter(
                    combined,
                    vf_dir,
                    TrainConfig(model_id=model_id, epochs=epochs, batch_size=4, lr=2e-4, tiny_ci=tiny_ci, seed=101),
                    device=device,
                )
                train_logs["vf_search_lora"] = vf_info
                vf_gen = load_peft_generator(vf_dir, model_id, device=device, tiny_ci=tiny_ci, include_premises=True)
                total_vf_train_s = sft_info["train_wall_s"] + vf_info["train_wall_s"]
                val_rows.append(
                    evaluate_variant(
                        "vf-search-lora", val_thms, repl_ctx, retriever, vf_gen.propose, budget,
                        traces_out=out_dir / "traces_val_vf_search_lora.jsonl",
                        train_wall_s=total_vf_train_s,
                    )
                )
                test_rows.append(
                    evaluate_variant(
                        "vf-search-lora", test_thms, repl_ctx, retriever, vf_gen.propose, budget,
                        traces_out=out_dir / "traces_test_vf_search_lora.jsonl",
                        train_wall_s=total_vf_train_s,
                    )
                )

                if run_ablations:
                    # Ablation 1: No retrieved premises
                    vf_noprem = NeuralTacticGenerator(vf_gen.model, vf_gen.tokenizer, include_premises=False)
                    ablation_rows.append(
                        evaluate_variant(
                            "ablation-no-premises", test_thms, repl_ctx, retriever, vf_noprem.propose,
                            SearchBudget(max_tokens=max_tokens, max_time_s=max_time_s, max_expansions=max_expansions, beam_width=beam_width, top_k_premises=0),
                            traces_out=out_dir / "traces_ablation_no_premises.jsonl",
                        )
                    )
                    # Ablation 2: Greedy B=1 (no search branching)
                    ablation_rows.append(
                        evaluate_variant(
                            "ablation-greedy-b1", test_thms, repl_ctx, retriever, vf_gen.propose,
                            SearchBudget(max_tokens=max_tokens, max_time_s=max_time_s, max_expansions=max_expansions, beam_width=1, top_k_premises=8),
                            traces_out=out_dir / "traces_ablation_greedy_b1.jsonl",
                        )
                    )
                    # Ablation 3: Reduced token budgets (128, 256)
                    for tok_cap in (128, 256):
                        ablation_rows.append(
                            evaluate_variant(
                                f"ablation-tok-{tok_cap}", test_thms, repl_ctx, retriever, vf_gen.propose,
                                SearchBudget(max_tokens=tok_cap, max_time_s=max_time_s, max_expansions=max_expansions, beam_width=beam_width, top_k_premises=8),
                            )
                        )

        adv_report = run_adversarial_suite(repl_ctx, manifest=manifest)
    finally:
        if should_close and isinstance(repl_ctx, LeanReplClient):
            repl_ctx.close()

    summary = {
        "model_id": model_id,
        "device": device,
        "budget": asdict(budget),
        "dense_retriever_fit_loss": round(fit_loss, 4),
        "retrieval_metrics": {"val": retrieval_val, "test": retrieval_test},
        "train_logs": train_logs,
        "val_results": val_rows,
        "test_results": test_rows,
        "ablations": ablation_rows,
        "adversarial_audit": adv_report,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "adversarial_audit.json").write_text(json.dumps(adv_report, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tactic Search & Learning Benchmark")
    parser.add_argument("--manifest", default="splits/split_manifest.json")
    parser.add_argument("--lean-dir", default="lean")
    parser.add_argument("--out-dir", default="artifacts")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["retrieval-only"],
        choices=["retrieval-only", "base-zero-shot", "sft-lora", "vf-search-lora"],
    )
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-0.5B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-time-s", type=float, default=15.0)
    parser.add_argument("--max-expansions", type=int, default=48)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--tiny-ci", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--run-ablations", action="store_true")
    args = parser.parse_args()

    summary = run_full_benchmark(
        manifest_path=Path(args.manifest),
        lean_dir=Path(args.lean_dir),
        out_dir=Path(args.out_dir),
        checkpoints_dir=Path(args.checkpoints_dir),
        variants=args.variants,
        model_id=args.model_id,
        device=args.device,
        max_tokens=args.max_tokens,
        max_time_s=args.max_time_s,
        max_expansions=args.max_expansions,
        beam_width=args.beam_width,
        epochs=args.epochs,
        tiny_ci=args.tiny_ci,
        use_mock=args.mock,
        run_ablations=args.run_ablations,
    )
    print(json.dumps({"test_results": summary["test_results"], "ablations": summary["ablations"]}, indent=2))


if __name__ == "__main__":
    main()
