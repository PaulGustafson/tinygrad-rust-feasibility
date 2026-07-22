# codexv3 feasibility study — setup & Step 1 findings

## Setup (reproducible)
- Pinned tinygrad commit: `9433790adb28c17e752ba47bd5c8fc8e5d45b26b` (2026-07-21), in `vendor/tinygrad`.
- Env: `uv venv .venv` (py3.12), `uv pip install -e ./vendor/tinygrad numpy tqdm llvmlite`.
- No clang/LLVM device at this commit; CPU backend shells to `$CC`. Only gcc present.
  Shim `tools/gcc-clangshim.sh` translates clang-only C to gcc: `ext_vector_type`→`vector_size`,
  `__builtin_bit_cast(float,)`→union helper, `-o -`→tmpfile, strips `--target`. Codegen unchanged.
- Cold compile = fresh process + `CACHELEVEL=0`. Pipeline: `Tensor.schedule_linear()` (Callify+Schedule)
  then `compile_linear()` (BEAM + per-kernel codegen/render + `Compiler.compile`). No execution.
- Instrumentation reused from tinygrad: `TRACK_MATCH_STATS=1` populates `ops.match_stats`
  (per-UPat `[fire,attempt,nonfire_t,fire_t]`, each UPat has `.location`). This attributes cost
  *by rule source file*, which cleanly isolates symbolic rules across all passes.
- Harness: `bench/models.py` (synth/resnet/transformer/llama builders), `bench/profile_compile.py`
  (phases | matchstats modes), `bench/aggregate.py`. Results in `results/`, report `report/step1_amdahl.md`.

## Run commands
```
source .venv/bin/activate
export PYTHONPATH="$PWD/vendor/tinygrad:$PWD/bench" CC="$PWD/tools/gcc-clangshim.sh" DEV=CPU CACHELEVEL=0
python3 bench/profile_compile.py <synth|resnet|transformer|llama> <phases|matchstats>
python3 bench/aggregate.py
```

## Step 1 headline (medians of 3)
- Cold compile splits into ~two big blobs: **rewrite engine 36–67%**, **kernel compilation 33–65%**
  (gcc; clang would be faster → rewrite share higher). "Remaining" (UOp construction, orchestration) <0.3%.
- **Symbolic-algebra rewriting (symbolic.py+divandmod.py) is small**: floor (pure fire time)
  2.8–4.3%; loose ceiling (fire+all attempt/early-reject overhead) 11–28% (28% only on the
  synthetic symbolic-heavy graph; real models 11–18%).
- The general PatternMatcher/graph_rewrite engine is a MUCH bigger, cleaner target than symbolic
  algebra specifically. ~360–380 rules present, ~160–176 fire; 3–4 rule attempts per unique UOp,
  ~8 attempts per fire.

## Implication for go/no-go (criterion 1: pass ≥5% of compile)
- Strictly symbolic-algebra: MARGINAL (floor ~3–4%, ceiling higher). 
- General rewrite engine: clearly PASS (36–67%). The architecture question should probably target
  the whole native matcher/engine, not just symbolic simplification.
- Decisive test remains Step 3 (conversion tax) — if Python↔Rust crossing costs more than the pass,
  it's dead regardless. Do that before final call.

## TODO
- Step 2: classify symbolic rule surface (declarative / guard / native / python-dependent / unclear);
  arg-type frequency table (derive NativeArg).
- Step 3: minimal PyO3 no-op Python→Rust→Python conversion, 4 variants, compute conversion tax.

## STUDY COMPLETE (2026-07-22)
- Step 2 done: `bench/classify_rules.py` (139 sym rules: 88 declarative / 28 guard / 20 native / 3 py-dependent;
  21 rules = 80% cost), `bench/argtypes.py` (100% representable, 0 opaque, 0 non-hashable).
- Step 3 done: `uop_bridge/` PyO3 arena; `bench/conversion_tax.py` (weighted tax vs sym=0.36, sidecar=0.22,
  resident 3-4 orders cheaper; exact reconstruction 499/500 identical). `bench/callsize.py` (resnet 22k calls,
  p50~10 nodes).
- Verdict: technical gates all PASS; economic case for symbolic-only port FAILS on modest share (3-6%) +
  IR churn (85 commits/mo on uop/). See `report/FEASIBILITY_REPORT.md`.
