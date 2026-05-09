# Reproducibility

This document describes how to reproduce the Ingrain results from a clean
machine. All sample sizes, seeds, and hyperparameters are parameterised — no
benchmark-specific constants are baked into the code.

## 1. Environment

- Python 3.10+ (tested on 3.10 and 3.11)
- An OpenAI-compatible chat + embedding endpoint (e.g. Azure OpenAI)
- ~5 GB free disk for the cache and the four downloaded benchmarks

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Credentials

```bash
cp .env.example .env
# fill in:
#   AZURE_OPENAI_API_KEY
#   AZURE_OPENAI_ENDPOINT
#   AZURE_OPENAI_API_VERSION
#   AZURE_OPENAI_CHAT_DEPLOYMENT     (e.g. gpt-4.1)
#   AZURE_OPENAI_EMBED_DEPLOYMENT    (e.g. text-embedding-3-large)
```

The Azure client (`src/ingrain_lib/azure.py`) honours rate-limit responses
with exponential backoff (12 attempts, up to 600 s/attempt, honours
`Retry-After` headers), and caches every response on disk under
`.cache/azure/` keyed by SHA-256 of `(deployment, payload)`. Reruns are free.

## 3. Datasets

```bash
./scripts/download_data.sh
```

Pulls the four benchmarks into `data/`:

| File                              | Source                                               |
|-----------------------------------|------------------------------------------------------|
| `locomo10.json`                   | snap-research/LoCoMo                                 |
| `longmemeval_s.json`              | xiaowu0162/LongMemEval (small split, 500 questions)  |
| `longmemeval_oracle.json`         | xiaowu0162/LongMemEval (oracle haystack)             |
| `hotpot_dev_distractor_v1.json`   | HotpotQA distractor dev                              |

If a dataset host is unreachable, point the loader at a locally-mirrored
copy by editing the `--data-paths` flag — the loader interface is in
`src/benchmarks/datasets/`.

## 4. Run

The single entrypoint is `scripts/run_benchmark.sh`. All sample sizes,
seeds, top-k, formula choice, and benchmark selection are passed via
environment variables — nothing is hardcoded.

```bash
# default: all four benchmarks, seed 42, top-k 5, formula "ensemble", full splits
./scripts/run_benchmark.sh

# subsample (e.g. quick smoke test)
LOCOMO_MAX=2 LME_MAX=10 LME_ORACLE_MAX=10 HOTPOT_MAX=10 \
    ./scripts/run_benchmark.sh

# a single benchmark, three seeds
BENCHMARKS="lme" SEEDS="42 123 999" ./scripts/run_benchmark.sh

# ablate the formula
FORMULA=ingrain ./scripts/run_benchmark.sh   # Ebbinghaus only
FORMULA=power   ./scripts/run_benchmark.sh   # Wickelgren–Wixted only
FORMULA=bayes   ./scripts/run_benchmark.sh   # ACT-R Bayesian only
FORMULA=ensemble ./scripts/run_benchmark.sh  # max(.,.,.)  — paper default
```

Per-cell artifacts land at `results/<benchmark>/<system>/seed-<N>.json`
and contain every per-question record (predicted answer, ground truth,
verdict, F1, retrieved-id list, latency, judge reasoning) plus a config
hash for the run.

Reruns are idempotent: existing seed JSONs are skipped unless
`--force` is passed to the underlying sweep.

## 5. Aggregating

```bash
PYTHONPATH=src python -m benchmarks.aggregate results/
```

Prints accuracy, F1, mean latency, total cost, and recall@5 per cell.

## 6. Hyperparameters

Defaults live in `src/ingrain_lib/config.py` as `IngrainConfig`. The values
used in the paper (held fixed across all four benchmarks; no per-dataset
tuning):

| Parameter          | Value | Description                              |
|--------------------|-------|------------------------------------------|
| `tau`              | 40    | base half-life in cycles                 |
| `theta_p`          | 0.30  | promote threshold (raw → fact)           |
| `theta_f`          | 0.01  | forget threshold                         |
| `dedup_threshold`  | 0.97  | cosine similarity for dedup              |
| `k_themes`         | 5     | k for k-means++ over fact embeddings     |
| `top_k_retrieval`  | 5     | retrieved memories per query             |

All can be overridden via CLI flags or by editing the dataclass.

## 7. Determinism

- `temperature=0` for both the answerer and the judge
- The Pyramid uses k-means++ with a fixed seed (`random_state=seed`)
- The Azure response cache pins LLM responses across reruns
- Memory-strength arithmetic is closed-form (no Monte Carlo, no sampling)

Three seeds (42, 123, 999) on LoCoMo produced bit-identical accuracy
under this policy.

## 8. Hardware notes

The pipeline is single-threaded and IO-bound on the LLM endpoint. A full
sweep across all four benchmarks (full splits, one seed) takes a few hours
on a saturated PAYG endpoint and a few minutes on cached reruns. Memory
footprint stays under 2 GB.
