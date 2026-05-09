"""Benchmark orchestrator CLI.

Single entrypoint that ties baselines × benchmarks × seeds together. Writes
a per-run JSON artifact to <output-dir>/<benchmark>/<system>/<seed>.json
with all per-question records, summary metrics, cost, and the config hash
needed for the reproducibility bundle.

Usage:
    python -m benchmarks.orchestrator \\
        --system ingrain --benchmark lme \\
        --data-path data/longmemeval_s.json \\
        --seed 42 \\
        --output-dir results/

Run with --help for the full flag list. Pass --max-items N to subsample the
benchmark; omit to evaluate on the full split.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np


SUPPORTED_SYSTEMS = ("full-context", "naive-rag", "ingrain")
SUPPORTED_BENCHMARKS = ("lme", "lme-oracle", "locomo", "hotpot")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _build_azure_client(args: argparse.Namespace, cache_dir: Path) -> Any:
    """Construct AzureClient from CLI args / env vars."""
    from ingrain_lib import AzureClient

    api_key = args.azure_api_key or os.environ.get("AZURE_OPENAI_API_KEY", "")
    if not api_key:
        raise SystemExit(
            "AZURE_OPENAI_API_KEY is required (set env var or pass --azure-api-key)."
        )
    return AzureClient(
        api_key=api_key,
        endpoint=args.azure_endpoint or os.environ.get(
            "AZURE_OPENAI_ENDPOINT", "https://api.core42.ai/"
        ),
        api_version=args.azure_api_version,
        deployment=args.chat_deployment,
        embedding_deployment=args.embed_deployment,
        cache_dir=cache_dir,
    )


def _build_baseline(args: argparse.Namespace, azure_client: Any) -> Any:
    """Construct the requested baseline."""
    if args.system == "full-context":
        from benchmarks.baselines.full_context import FullContextBaseline
        return FullContextBaseline(
            azure_client=azure_client, deployment=args.chat_deployment,
        )

    if args.system == "naive-rag":
        from benchmarks.baselines.naive_rag import NaiveRAGBaseline
        return NaiveRAGBaseline(
            azure_client=azure_client, deployment=args.chat_deployment,
            top_k=args.top_k,
        )

    if args.system == "ingrain":
        from ingrain_lib import IngrainConfig

        from benchmarks.baselines.ingrain import IngrainBaseline
        if args.config_path:
            cfg = IngrainConfig.load(args.config_path)
        else:
            cfg = IngrainConfig(agent_role="benchmark agent", tau=40.0)
        return IngrainBaseline(
            azure_client=azure_client, config=cfg,
            formula_name=args.formula, top_k=args.top_k,
            deployment=args.chat_deployment,
        )

    raise ValueError(f"Unknown system: {args.system}")


def _load_items(args: argparse.Namespace) -> list:
    if args.benchmark in ("lme", "lme-oracle"):
        from benchmarks.datasets.lme_loader import load_lme
        return load_lme(args.data_path, max_items=args.max_items)
    if args.benchmark == "locomo":
        from benchmarks.datasets.locomo_loader import load_locomo
        return load_locomo(args.data_path, max_conversations=args.max_items)
    if args.benchmark == "hotpot":
        from benchmarks.datasets.hotpot_loader import load_hotpot
        return load_hotpot(args.data_path, max_items=args.max_items)
    raise ValueError(f"Unknown benchmark: {args.benchmark}")


def _run_benchmark(
    args: argparse.Namespace, baseline: Any, items: list, judge_client: Any,
) -> Any:
    if args.benchmark in ("lme", "lme-oracle"):
        from benchmarks.runners.lme import run_lme
        return run_lme(baseline, items, judge_client, seed=args.seed,
                       benchmark_name=args.benchmark)
    if args.benchmark == "locomo":
        from benchmarks.runners.locomo import run_locomo
        return run_locomo(baseline, items, judge_client, seed=args.seed)
    if args.benchmark == "hotpot":
        from benchmarks.runners.hotpot import run_hotpot
        return run_hotpot(baseline, items, judge_client, seed=args.seed)
    raise ValueError(f"Unknown benchmark: {args.benchmark}")


def _config_hash(args: argparse.Namespace) -> str:
    """SHA-256 hash of the run configuration for the reproducibility bundle."""
    payload = {
        "system": args.system,
        "benchmark": args.benchmark,
        "seed": args.seed,
        "top_k": args.top_k,
        "formula": args.formula,
        "chat_deployment": args.chat_deployment,
        "embed_deployment": args.embed_deployment,
        "azure_api_version": args.azure_api_version,
        "max_items": args.max_items,
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _serialize_result(result: Any, args: argparse.Namespace, elapsed: float) -> dict:
    return {
        "system": result.system,
        "benchmark": result.benchmark,
        "seed": result.seed,
        "config_hash": _config_hash(args),
        "wall_time_seconds": round(elapsed, 2),
        "summary": {
            "n": len(result.records),
            "accuracy": round(result.accuracy(), 4),
            "avg_f1": round(result.avg_f1(), 4),
            "avg_latency_ms": int(
                sum(r.elapsed_ms for r in result.records) / max(1, len(result.records))
            ),
        },
        "cost": result.cost,
        "records": [asdict(r) if dataclasses.is_dataclass(r) else r for r in result.records],
    }


def _write_artifact(payload: dict, output_dir: Path, args: argparse.Namespace) -> Path:
    out = output_dir / args.benchmark / args.system / f"seed-{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="benchmarks.orchestrator",
        description="Run a memory baseline over a benchmark and write a per-run artifact.",
    )
    p.add_argument("--system", required=True, choices=SUPPORTED_SYSTEMS)
    p.add_argument("--benchmark", required=True, choices=SUPPORTED_BENCHMARKS)
    p.add_argument("--data-path", required=True, type=Path,
                   help="Path to the benchmark data file (json or jsonl).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-items", type=int, default=None,
                   help="Optional truncation for smoke / dev runs.")
    p.add_argument("--top-k", type=int, default=5,
                   help="Retrieval depth for RAG-style baselines.")
    p.add_argument("--formula", type=str, default="ingrain",
                   help="Decay formula name for Ingrain (only used when system=ingrain).")
    p.add_argument("--config-path", type=Path, default=None,
                   help="Optional IngrainConfig JSON path (defaults to standard config).")
    p.add_argument("--output-dir", type=Path, default=Path("runs/"),
                   help="Where to write the per-run artifact.")
    p.add_argument("--cache-dir", type=Path, default=Path(".cache/azure"),
                   help="Azure response cache (shared across runs).")
    p.add_argument("--chat-deployment", type=str, default="gpt-4.1")
    p.add_argument("--embed-deployment", type=str, default="text-embedding-3-large")
    p.add_argument("--azure-api-version", type=str, default="2024-10-21")
    p.add_argument("--azure-endpoint", type=str, default=None)
    p.add_argument("--azure-api-key", type=str, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="Build everything but don't execute the benchmark.")
    return p


def run(argv: list | None = None) -> int:
    args = build_parser().parse_args(argv)

    _seed_everything(args.seed)
    print(f"[orchestrator] system={args.system} benchmark={args.benchmark} seed={args.seed}")

    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    azure_client = _build_azure_client(args, cache_dir)
    baseline = _build_baseline(args, azure_client)
    items = _load_items(args)
    print(f"[orchestrator] loaded {len(items)} items from {args.data_path}")

    if args.dry_run:
        print("[orchestrator] dry-run: skipping execution")
        return 0

    t0 = time.time()
    result = _run_benchmark(args, baseline, items, judge_client=azure_client)
    elapsed = time.time() - t0

    payload = _serialize_result(result, args, elapsed)
    out = _write_artifact(payload, Path(args.output_dir), args)

    s = payload["summary"]
    print(
        f"[orchestrator] done in {elapsed:.1f}s — "
        f"acc={s['accuracy']:.3f} f1={s['avg_f1']:.3f} n={s['n']}"
    )
    print(f"[orchestrator] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
