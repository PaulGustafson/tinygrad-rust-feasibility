"""Step 3: no-op Python<->Rust conversion-tax benchmark.

Captures the ACTUAL sinks tinygrad's graph_rewrite operates on (faithful to the real
call-size distribution from callsize.py), then measures, per size bucket:

  python_pass_ns       - one existing Python pass over the sink (graph_rewrite, empty PM = engine
                         traversal+rebuild; and sym PM = the real symbolic pass)
  python_to_rust_ns    - build Rust arena from Python DAG (full native arg decode)
  rust_to_python_ns    - reconstruct Python DAG from resident arena (hits hash-cons cache)
  round_trip_ns        - to_rust + from_rust in one FFI call
  native_arena_build_ns- to_rust_sidecar (structural only, preserve Python nodes)
  resident_reuse_ns    - one resident native no-op pass over the arena (no crossing)
  sidecar_roundtrip_ns - to_rust_sidecar + return preserved root (rust->py ~free)

conversion tax = (python_to_rust + rust_to_python) / python_pass  (vs the sym pass)

Run: DEV=CPU CACHELEVEL=0 CC=... python3 bench/conversion_tax.py
"""
import sys, os, json, time, collections, statistics as stt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "tinygrad"))
sys.path.insert(0, os.path.dirname(__file__))
import tinygrad.uop.ops as ops
from tinygrad.uop.ops import UOp, PatternMatcher, graph_rewrite as _gr
from tinygrad.uop.symbolic import sym
from tinygrad import Tensor
from tinygrad.engine.realize import compile_linear
import models
import uop_bridge

EMPTY_PM = PatternMatcher([])

def bucket_of(n):
  return ("1-8" if n <= 8 else "9-32" if n <= 32 else "33-128" if n <= 128
          else "129-1k" if n <= 1024 else ">1k")
BUCKETS = ["1-8", "9-32", "33-128", "129-1k", ">1k"]

def capture_sinks(model, per_bucket=40):
  """Collect real graph_rewrite sinks, capped per size bucket, keeping references alive."""
  pool = collections.defaultdict(list)
  orig = ops.graph_rewrite
  def wrapped(sink, pm, *a, **k):
    try:
      n = len(sink.toposort()); b = bucket_of(n)
      if len(pool[b]) < per_bucket: pool[b].append((sink, n))
    except Exception: pass
    return orig(sink, pm, *a, **k)
  patched = []
  for mod in list(sys.modules.values()):
    if mod is None: continue
    try:
      if getattr(mod, "graph_rewrite", None) is orig: setattr(mod, "graph_rewrite", wrapped); patched.append(mod)
    except Exception: pass
  outs = models.BUILDERS[model]()
  compile_linear(Tensor.schedule_linear(*outs))
  for mod in patched: setattr(mod, "graph_rewrite", orig)  # restore
  return pool

def timeit(fn, budget_ms=15.0, max_iters=5000):
  # warmup + calibrate
  fn()
  t0 = time.perf_counter_ns(); fn(); one = max(time.perf_counter_ns() - t0, 1)
  iters = min(max(int(budget_ms * 1e6 / one), 3), max_iters)
  best = float("inf")
  for _ in range(3):
    st = time.perf_counter_ns()
    for _ in range(iters): fn()
    best = min(best, (time.perf_counter_ns() - st) / iters)
  return best  # ns per call

def bench_sink(sink, n):
  # python baselines
  py_empty = timeit(lambda: _gr(sink, EMPTY_PM))
  py_sym   = timeit(lambda: _gr(sink, sym))
  # conversions
  p2r      = timeit(lambda: uop_bridge.to_rust(sink))
  p2r_side = timeit(lambda: uop_bridge.to_rust_sidecar(sink))
  rt       = timeit(lambda: uop_bridge.round_trip(sink, UOp))
  # resident arena (build once, reuse)
  arena = uop_bridge.to_rust(sink)
  r2p    = timeit(lambda: arena.to_python(UOp))
  r2p_side = timeit(lambda: arena.to_python_sidecar())
  resident = timeit(lambda: arena.resident_noop(1))
  bytes_est = arena.bytes_estimate()
  return {
    "nodes": n, "arena_nodes": arena.n_nodes(),
    "python_pass_empty_ns": py_empty, "python_pass_sym_ns": py_sym,
    "python_to_rust_ns": p2r, "native_arena_build_ns": p2r_side,
    "rust_to_python_ns": r2p, "sidecar_rust_to_python_ns": r2p_side,
    "round_trip_ns": rt, "resident_reuse_ns": resident,
    "bytes_per_node": bytes_est / max(n, 1),
    "nodes_per_second_p2r": n / (p2r * 1e-9),
    # conversion tax vs the real symbolic pass, and vs a bare engine pass
    "tax_vs_sym": (p2r + r2p) / py_sym if py_sym else None,
    "tax_vs_empty": (p2r + r2p) / py_empty if py_empty else None,
    "tax_sidecar_vs_sym": (p2r_side + r2p_side) / py_sym if py_sym else None,
  }

def main():
  # capture across models, merge pools
  pool = collections.defaultdict(list)
  for m in ["resnet", "transformer", "llama", "synth"]:
    p = capture_sinks(m, per_bucket=15)
    for b, lst in p.items(): pool[b].extend(lst)
  # empirical call weights per bucket (from callsize.py histograms, resnet-dominated)
  weights = {"1-8": 0.42, "9-32": 0.50, "33-128": 0.05, "129-1k": 0.02, ">1k": 0.01}

  results = {}
  for b in BUCKETS:
    samples = pool.get(b, [])[:12]
    if not samples: continue
    rows = [bench_sink(s, n) for (s, n) in samples]
    agg = {}
    for k in rows[0]:
      vals = [r[k] for r in rows if r[k] is not None]
      agg[k] = stt.median(vals) if vals else None
    agg["n_samples"] = len(rows)
    results[b] = agg

  # distribution-weighted conversion tax
  wtax_sym = wtax_empty = wtax_side = wsum = 0.0
  for b, w in weights.items():
    if b in results and results[b]["tax_vs_sym"] is not None:
      wtax_sym += w * results[b]["tax_vs_sym"]; wtax_empty += w * results[b]["tax_vs_empty"]
      wtax_side += w * results[b]["tax_sidecar_vs_sym"]; wsum += w
  summary = {
    "by_bucket": results,
    "weights": weights,
    "distribution_weighted_tax_vs_sym": wtax_sym / wsum if wsum else None,
    "distribution_weighted_tax_vs_empty": wtax_empty / wsum if wsum else None,
    "distribution_weighted_sidecar_tax_vs_sym": wtax_side / wsum if wsum else None,
  }
  json.dump(summary, open(os.path.join(os.path.dirname(__file__), "..", "results", "step3_conversion_tax.json"), "w"), indent=2)

  print(f"{'bucket':8s} {'nodes':>6s} {'py_sym_ns':>10s} {'p2r_ns':>9s} {'r2p_ns':>9s} {'roundtrip':>10s} "
        f"{'resident':>9s} {'tax/sym':>8s} {'tax/empty':>9s} {'side_tax':>8s}")
  for b in BUCKETS:
    if b not in results: continue
    r = results[b]
    print(f"{b:8s} {r['nodes']:6.0f} {r['python_pass_sym_ns']:10.0f} {r['python_to_rust_ns']:9.0f} "
          f"{r['rust_to_python_ns']:9.0f} {r['round_trip_ns']:10.0f} {r['resident_reuse_ns']:9.0f} "
          f"{r['tax_vs_sym']:8.2f} {r['tax_vs_empty']:9.2f} {r['tax_sidecar_vs_sym']:8.2f}")
  print(f"\ndistribution-weighted conversion tax vs SYM pass:   {summary['distribution_weighted_tax_vs_sym']:.2f}")
  print(f"distribution-weighted conversion tax vs EMPTY pass: {summary['distribution_weighted_tax_vs_empty']:.2f}")
  print(f"distribution-weighted SIDECAR tax vs SYM pass:      {summary['distribution_weighted_sidecar_tax_vs_sym']:.2f}")
  print("\nThresholds: <0.25 per-pass conversion viable; 0.25-1.0 needs native speedup; >1.0 keep resident; >>1.0 abandon boundary.")

if __name__ == "__main__":
  main()
