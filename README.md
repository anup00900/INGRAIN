# Ingrain — A Deterministic Pyramid Memory Architecture for LLM Agents

Reference implementation of **Ingrain**, a memory architecture that
restricts the LLM to two roles only — entity extraction at ingest and
answer generation at query — and delegates the entire memory lifecycle
(decay, promote, prune, rank) to closed-form arithmetic over cached
embeddings.

A scalar memory-strength score is computed as the **upper envelope of
three psychologically grounded forgetting curves**:

```
M_ingrain = R · ln(f+1) · exp(-t / τD)              # Ebbinghaus exponential
M_power   = R · ln(f+1) · t^(-1 / τD)               # Wickelgren–Wixted power law
M_bayes   = posterior(R, f) · ln(f+1) · exp(-t / τD) # ACT-R Bayesian rational analysis
M_ens     = max(M_ingrain, M_power, M_bayes)        # ensemble
```

`D` is a local **embedding density** modulator: lonely memories decay
slowly, crowded ones decay quickly (modelling retroactive interference).
All four tiers of the **Pyramid+** (`raw → facts → themes → worldview`)
are built without LLM summarisation — themes are deterministic k-means++
clusters, worldview is the top right singular vector of the
theme-centroid matrix.

## Headline results

| Benchmark              | Ingrain | Strongest cited baseline       |
|------------------------|---------|--------------------------------|
| LongMemEval-S          | 0.933   | Mastra Observational 0.950     |
| LoCoMo                 | 0.615   | MemMachine v0.2 0.917          |
| LongMemEval-Oracle     | 0.533   | Full-context oracle 0.824      |
| HotpotQA distractor    | 0.800   | MemMachine retrieval 0.932     |

Ingrain matches LongMemEval-S SOTA within 0.017 and outperforms Zep /
Graphiti by ~22 points, while using **zero LLM calls** in the write
path and producing **bit-identical** memory states across seeds.

## Repository layout

```
src/
  ingrain_lib/                 # the memory engine
    engine.py                    # MemoryEngine (record / cycle / query)
    formulas.py                  # M_ingrain, M_power, M_bayes, M_ens
    pyramid.py                   # raw → facts → themes → worldview
    retrieval.py                 # cosine + top-k
    scoring.py                   # R, D, momentum
    entities.py                  # entity extraction (single LLM call)
    azure.py                     # rate-limited Azure / OpenAI client + cache
    config.py, types.py, innovations.py
  benchmarks/
    orchestrator.py              # cell-level orchestration
    sweep.py                     # multi-system / multi-benchmark sweep
    judge.py                     # LLM-as-judge
    metrics.py                   # f1, recall@k
    aggregate.py                 # JSON → leaderboards
    baselines/                   # ingrain.py + reference baselines
    runners/                     # per-benchmark runners
    datasets/                    # loaders (LoCoMo, LME, HotpotQA)

scripts/
  download_data.sh             # fetch the 4 benchmarks into data/
  run_benchmark.sh             # parameterised sweep (env-var driven)
  check_status.sh              # progress check during long runs

results/                       # per-cell records: results/<bench>/<system>/seed-N.json
data/                          # downloaded datasets (created by download_data.sh)
.cache/                        # Azure response cache (created at runtime)
logs/                          # run logs (created at runtime)

requirements.txt               # python deps
.env.example                   # template for Azure / OpenAI credentials
LICENSE                        # MIT
REPRODUCIBILITY.md             # step-by-step reproduction guide
```

## Quick start

```bash
# 1. install python deps
python -m pip install -r requirements.txt

# 2. configure credentials
cp .env.example .env
$EDITOR .env

# 3. fetch the 4 benchmarks
./scripts/download_data.sh

# 4. run Ingrain across all 4 benchmarks (full splits)
./scripts/run_benchmark.sh

# subsample for a smoke test
LOCOMO_MAX=2 LME_MAX=10 LME_ORACLE_MAX=10 HOTPOT_MAX=10 \
    ./scripts/run_benchmark.sh
```

See `REPRODUCIBILITY.md` for full configuration, env-var knobs, hardware
notes, ablation flags, and the determinism guarantees.

## License

MIT — see `LICENSE`.
