# tinygrad symbolic-rewrite → Rust: Milestone-0 feasibility report

**Study date:** 2026-07-22 · **Pinned tinygrad:** `9433790adb28c17e752ba47bd5c8fc8e5d45b26b`
(2026-07-21, `move _broadcasted to ElementwiseMixin`). Delta to HEAD at study start: 1 day / 0 commits
(the study itself took ~1 hour; no upstream churn occurred *during* it — but see §6 for the churn *rate*).

**Question (from `codexv3.txt`):** not whether the architecture is conceptually sound, but whether the
**measured boundary economics** justify writing a Rust symbolic matcher / native rewrite engine for tinygrad.

**Bottom line:** Every *technical* gate passes cleanly — the DAG is 100% representable with no opaque
Python objects, the hot matching loop needs no Python callbacks, round-trip reconstruction is exact, and
a resident-graph conversion is cheap. But the *economic* case for a **symbolic-only** port is weak:
symbolic algebra is ~3–6 % of cold-compile latency (realistic), so even a perfect native port yields a
few-percent end-to-end win, and the IR churns at ~85 commits/month, which a downstream Rust mirror cannot
track within the stated maintenance budget. **Recommendation: do not build a downstream symbolic-only
extension. If pursued at all, only as a *resident* general rewrite engine, co-developed upstream.**

---

## 1. Method (reproducibility)

- Env: `uv` venv, py3.12, tinygrad installed editable from `vendor/tinygrad`. Device = `CPU`.
  No clang/LLVM on the box → CPU backend driven through `tools/gcc-clangshim.sh`, a thin translator
  (`ext_vector_type`→`vector_size`, `__builtin_bit_cast`→union helper, stdout-object shim). **tinygrad's
  codegen is unchanged**; only the final C text is adapted for gcc. Correctness spot-checked vs numpy
  (matmul, softmax).
- Cold compile = fresh process + `CACHELEVEL=0`; pipeline `Tensor.schedule_linear()` (Callify+Schedule)
  then `compile_linear()` (BEAM + per-kernel codegen/render + `Compiler.compile`). **No kernel execution.**
- Instrumentation is tinygrad's own `TRACK_MATCH_STATS` (per-`UPat` `[fire,attempt,nonfire_t,fire_t]`,
  each `UPat` carries `.location`) — this attributes cost **by rule source file**, cleanly isolating
  symbolic rules across all passes, exactly as the codexv3 execution notes anticipated.
- Workloads: `synth` (symbolic-index-heavy synthetic), `resnet` (ResNet-18 fwd), `transformer`
  (2-layer), `llama` (4-layer, prefill-8, kv-cache disabled). Harness in `bench/`, raw data in `results/`.

Caveat: gcc is slower than tinygrad's default clang, so the **kernel-compile share below is an upper
bound**; with clang the rewrite-engine share would be *higher*, strengthening the conclusions.

## 2. Step 1 — the Amdahl ceiling

Cold compile decomposes into **two big blobs**: the Python rewrite engine and the C kernel compiler.
"Remaining" (UOp construction, orchestration) is <0.3 %.

| workload | total | kernel-compile (gcc, upper bnd) | rewrite engine (all rules+traversal) | remaining | #kernels |
|---|--:|--:|--:|--:|--:|
| synth | 590 ms | 38 % | **62 %** | 0.3 % | 5 |
| resnet | 12 725 ms | 33 % | **67 %** | 0.1 % | 19 |
| transformer | 4 936 ms | 65 % | **36 %** | 0.1 % | 37 |
| llama | 3 951 ms | 46 % | **54 %** | 0.2 % | 52 |

**Symbolic algebra specifically** (`symbolic.py` + `divandmod.py`, attributed by rule file):

| workload | floor (fire-time only) | ceiling (fire + all attempt/early-reject) |
|---|--:|--:|
| synth | 4.2 % | 28.1 % |
| resnet | 4.3 % | 18.1 % |
| transformer | 2.9 % | 10.6 % |
| llama | 2.8 % | 11.4 % |

The floor is pure successful-rewrite work; the ceiling adds every failed match attempt and early-reject —
i.e. the Python matcher overhead a native matcher could also eliminate (the ceiling numerator is measured
under instrumentation over a clean denominator, so it over-states — treat as a loose upper bound).

**Reading:** symbolic-algebra alone is a **marginal** target (~3–6 % realistic). The *general* rewrite
engine (all rules + the `graph_rewrite` driver) is a **much larger and cleaner** target at 36–67 %.
This is the first place the study contradicts the framing: the prize is the engine, not symbolic algebra.

## 3. Step 2 — the rule surface

The composed `sym` matcher = **139 rules**. Classified by inspecting each replacement function:

| class | #rules | % of symbolic-matcher time | % of fires |
|---|--:|--:|--:|
| declarative (pure structural) | 88 | 38.1 % | 43.1 % |
| declarative + guard (arith/type predicate) | 28 | 12.8 % | 21.0 % |
| native handwritten (arith helper / bounds) | 20 | 34.3 % | 35.6 % |
| **python-dependent** (re-enters rewriter) | **3** | 14.8 % | **0.2 %** |

- **21 of 139 rules account for 80 % of symbolic-matcher cost.** A native port need not be a general
  declarative IR — a couple dozen hot rules dominate.
- The hot rules are arithmetic folding (`fold_const_alu`, `fold_add_divmod_recombine`, div/mod, commutative
  reorder, min==max folding, two-stage ALU) — **declarative or native, no Python callbacks in the hot loop.**
- Only **3 rules are python-dependent** (`simplify_valid`, `gated_given_valid`, and the AND-clause valid
  folder). They fire **0.2 % of the time** and their "Python dependence" is re-entrancy into the rewriter
  (`.substitute`/`.simplify`) — in a *resident* Rust engine those become recursive native calls, not
  Python callbacks.

**Arg vocabulary → NativeArg (derived, not designed).** Walking 1 947 unique UOps across all four
workloads: **100 % representable without opaque Python objects, 0 non-hashable args.** RANGE carries
`(int, AxisType)`; symbolic-relevant ops carry only `None / int / bool / float / tuple<int>`. The enum need
be no richer than:

```
enum NativeArg { None, Bool(bool), Int(i64), FloatBits(u64), IntTuple(Box<[i64]>),
                 DType(DTypeId), Enum(u16), /* records (ParamArg/KernelInfo) as structs */ }
```
Float stored as bits for exact structural fidelity (confirmed necessary by the round-trip test).

## 4. Step 3 — the conversion tax

`graph_rewrite` is called on **many small graphs**, not one big sink (resnet: **22 041 calls**, p50 ≈ 8–12
nodes, mean ≈ 25–49, 80–94 % of calls ≤ 32 nodes). Fixed per-call FFI overhead therefore dominates — this
is the regime where residency wins. Measured with a real PyO3 arena bridge (`uop_bridge/`) over the
*actual* captured sinks:

| bucket (nodes) | py sym-pass | py→rust | rust→py | round-trip | resident no-op pass | tax = (p→r+r→p)/sym |
|---|--:|--:|--:|--:|--:|--:|
| 1–8 (≈4) | 10.8 µs | 1.9 µs | 1.4 µs | 3.8 µs | **0.08 µs** | 0.31 |
| 9–32 (≈16) | 36 µs | 8.7 µs | 4.8 µs | 13.6 µs | **0.09 µs** | 0.44 |
| 33–128 (≈51) | 353 µs | 26 µs | 16 µs | 43 µs | **0.12 µs** | 0.13 |
| 129–1k (≈318) | 14.7 ms | 200 µs | 180 µs | 428 µs | **0.46 µs** | 0.02 |
| >1k (≈1181) | 13.4 ms | 673 µs | 1.05 ms | 1.82 ms | **1.4 µs** | 0.13 |

Distribution-weighted (per the empirical call-size histogram):

- **conversion tax vs the symbolic pass = 0.36** → the "0.25–1.0: a meaningful native speedup is required"
  band. Per-pass crossing is *not* free but is cheaper than the pass it replaces.
- **vs a bare engine traversal (empty matcher) = 0.75** → converting costs ~¾ of one Python traversal.
- **sidecar tax (preserve Python nodes, build only a structural index, rust→py ≈ free) = 0.22** → *below*
  the 0.25 per-pass-viable threshold.
- **resident no-op pass = 0.08–1.4 µs — three to four orders of magnitude cheaper than the Python pass.**
  Once the graph is resident in Rust, native passes are essentially free; the single conversion amortizes
  across the ~22 k rewrite invocations.

**Exact reconstruction (criterion 5):** round-tripping 500 real sinks → **499 return the identical
hash-consed object, 1 structurally-equal, 0 failures.** Reconstruction is exact.

## 5. Go / No-Go against the codexv3 criteria

**Milestone 0 → 1 gates:**

| # | criterion | verdict | evidence |
|---|---|---|---|
| 1 | target pass ≥5 % of compile *or* independent architectural value | ⚠️ **marginal** | symbolic alone 3–6 %; general engine 36–67 % |
| 2 | ≥95 % of nodes representable without opaque Python | ✅ **pass** | 100 %, 0 opaque, 0 non-hashable |
| 3 | dominant rules run without Python callbacks | ✅ **pass** | hot 21 rules are declarative/native; 3 py-dependent rules = 0.2 % of fires |
| 4 | no-op conversion < existing pass *or* credible resident design | ✅ **pass (both)** | tax 0.36 < 1.0; resident 3–4 orders cheaper |
| 5 | exact DAG reconstruction possible | ✅ **pass** | 499/500 identical, 0 fail |

**Stop / pivot signals:**

| signal | present? |
|---|---|
| Python callbacks in the hot matching loop | ❌ no |
| conversion consumes most attainable savings | ⚠️ **yes for naive per-pass** (0.36 × 22 k crossings); ❌ no if resident |
| exact rewrite behavior cannot be reproduced | ❌ no (DAG exact; firing-sequence parity not yet tested — a M1 task) |
| opaque Python args throughout hot path | ❌ no |
| gains only in synthetic graphs | ⚠️ partly — symbolic share is real but modest on real models |
| **maintaining the extension requires tracking broad internal churn** | 🔴 **YES — decisive (see §6)** |
| profiling identifies a larger, cleaner bottleneck | ⚠️ **yes** — the general engine (36–67 %) dwarfs symbolic algebra |

## 6. The decisive factor: maintenance economics

Technical feasibility is green, but the value/maintenance ratio is not. In the **30 days before the pinned
commit**: `tinygrad/uop/ops.py` — **69 commits**; `symbolic.py` — **17 commits**; `divandmod.py` — 4;
`tinygrad/uop/` overall — **85 commits**; codegen 44; schedule 36 (200 commits total repo-wide). Net
**+2 799 / −476 lines** in the symbolic/ops core alone.

The Milestone-1→2 bar is "upstream adaptation below roughly one engineer-day per month." A downstream Rust
mirror of `symbolic.py` would have to absorb ~17 rule-level changes/month plus ~69 engine changes/month on
`ops.py` — the exact "tracking a rapidly changing, large portion of tinygrad" stop condition. Combined with
a symbolic-only end-to-end ceiling of a few percent, the payback does not clear the maintenance cost.

## 7. Recommendation

1. **Do not build a downstream symbolic-only Rust extension.** The measured economics don't justify it:
   modest share (3–6 %), and prohibitive churn on the target surface — despite clean technical feasibility.
2. **The boundary itself is healthy.** 100 % representable, exact reconstruction, callback-free hot path,
   and a resident conversion that is 3–4 orders cheaper than re-crossing per pass. Nothing here is
   architecturally blocked; the blocker is *value ÷ maintenance*, not *possibility*.
3. **If tinygrad-native acceleration is pursued, target the resident general rewrite engine, upstream.**
   The prize is the whole `graph_rewrite` + `PatternMatcher` machinery (36–67 % of compile), kept resident
   in Rust so the 22 k per-compile crossings collapse to one — and developed *in* tinygrad so churn is a
   commit, not a re-port. A symbolic slice is a reasonable *first module* of that engine, but only inside
   the resident design, never as a per-pass converter.
4. **Cheaper wins to check first:** kernel compilation is 33–65 % of cold compile here — a compile cache /
   faster backend / fewer-kernel scheduling may beat any rewrite-engine port on effort-adjusted latency.

## 8. Timebox & artifacts

One session. Artifacts: `bench/` (profiler, classifier, arg-types, call-size, conversion-tax harnesses),
`uop_bridge/` (PyO3 arena bridge), `results/*.json` (raw), `report/step1_amdahl.md`, `PINNED_COMMIT.txt`,
`tools/gcc-clangshim.sh`. No general trace format or polished harness was built — per the codexv3 warning
against the study growing its own infrastructure.
