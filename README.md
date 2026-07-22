# tinygrad symbolic-rewrite → Rust: a Milestone-0 feasibility study

A cheap, timeboxed study of whether it is worth porting tinygrad's symbolic / graph-rewrite
machinery to Rust (via PyO3). The goal was **not** to build a Rust matcher, but to measure the
boundary economics and make a go/no-go decision.

**Verdict:** every *technical* gate passes (the UOp DAG is 100% representable with no opaque Python
objects, the hot matching loop needs no Python callbacks, round-trip reconstruction is exact, and a
resident-graph conversion is cheap) — but the *economic* case for a downstream, symbolic-only port
**fails**: symbolic algebra is only ~3–6% of cold-compile latency, and tinygrad's IR churns at
~85 commits/month, which a downstream Rust mirror cannot track. See
**[`report/FEASIBILITY_REPORT.md`](report/FEASIBILITY_REPORT.md)** for the full argument and data.

## Layout

| path | what |
|---|---|
| `report/FEASIBILITY_REPORT.md` | the deliverable: full report + go/no-go |
| `report/step1_amdahl.md` | generated cold-compile Amdahl table |
| `bench/` | profiling / classification / arg-type / call-size / conversion-tax harnesses |
| `uop_bridge/` | minimal PyO3 arena bridge (Python UOp DAG ↔ Rust arena) |
| `results/*.json` | raw measurements |
| `tools/gcc-clangshim.sh` | codegen-preserving clang→gcc C shim (this box had no clang) |
| `PINNED_COMMIT.txt` | the tinygrad commit everything is pinned to |
| `codexv3.txt` | the original study brief |

## Reproducing

```bash
git clone https://github.com/tinygrad/tinygrad vendor/tinygrad
git -C vendor/tinygrad checkout $(awk '/^commit:/{print $2}' PINNED_COMMIT.txt)
uv venv .venv && source .venv/bin/activate
uv pip install -e ./vendor/tinygrad numpy tqdm maturin
( cd uop_bridge && maturin develop --release )

export PYTHONPATH="$PWD/vendor/tinygrad:$PWD/bench" CC="$PWD/tools/gcc-clangshim.sh" DEV=CPU CACHELEVEL=0
for m in synth resnet transformer llama; do
  python3 bench/profile_compile.py $m phases
  python3 bench/profile_compile.py $m matchstats
done
python3 bench/aggregate.py          # Amdahl table
python3 bench/classify_rules.py     # rule classification
python3 bench/argtypes.py           # NativeArg derivation
python3 bench/callsize.py resnet    # graph_rewrite call-size distribution
python3 bench/conversion_tax.py     # Python↔Rust conversion tax
```

Pinned to tinygrad `9433790` (2026-07-21); numbers are commit-specific by design — tinygrad's
compiler and IR are actively developed.
