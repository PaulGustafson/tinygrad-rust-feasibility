"""Step 3 prep: empirical distribution of graph_rewrite (calls x sink size).

The conversion tax must be weighted over the real distribution of call sizes, because
symbolic rewriting is invoked many times on small graphs; fixed per-call FFI overhead
dominates when the typical call touches few nodes. Records, per graph_rewrite call, the
number of unique UOps in the sink.

Run: DEV=CPU CACHELEVEL=0 CC=... python3 bench/callsize.py <model>
"""
import sys, os, json, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "tinygrad"))
sys.path.insert(0, os.path.dirname(__file__))
import tinygrad.uop.ops as ops
from tinygrad import Tensor
from tinygrad.engine.realize import compile_linear
import models

def main():
  model = sys.argv[1] if len(sys.argv) > 1 else "resnet"
  sizes = []
  orig = ops.graph_rewrite
  def wrapped(sink, pm, *a, **k):
    try: n = len(sink.toposort())
    except Exception: n = -1
    sizes.append(n)
    return orig(sink, pm, *a, **k)
  patched = 0
  for mod in list(sys.modules.values()):
    if mod is None: continue
    try:
      if getattr(mod, "graph_rewrite", None) is orig: setattr(mod, "graph_rewrite", wrapped); patched += 1
    except Exception: pass

  outs = models.BUILDERS[model]()
  compile_linear(Tensor.schedule_linear(*outs))

  sizes = [s for s in sizes if s >= 0]
  sizes.sort()
  n = len(sizes)
  def pct(p): return sizes[min(int(p/100*n), n-1)] if n else 0
  # histogram buckets
  buckets = collections.Counter()
  for s in sizes:
    b = ("1" if s <= 1 else "2-8" if s <= 8 else "9-32" if s <= 32 else "33-128" if s <= 128
         else "129-1k" if s <= 1024 else "1k-10k" if s <= 10240 else ">10k")
    buckets[b] += 1
  order = ["1","2-8","9-32","33-128","129-1k","1k-10k",">10k"]
  out = {"model": model, "n_calls": n, "total_nodes_visited": sum(sizes),
         "min": sizes[0] if n else 0, "p50": pct(50), "p90": pct(90), "p99": pct(99),
         "max": sizes[-1] if n else 0, "mean": sum(sizes)/n if n else 0,
         "histogram": {k: buckets.get(k, 0) for k in order},
         "pct_calls_le_32": 100*sum(1 for s in sizes if s <= 32)/n if n else 0,
         "pct_nodes_in_calls_le_32": 100*sum(s for s in sizes if s <= 32)/max(sum(sizes),1)}
  json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", f"{model}.callsize.json"), "w"), indent=2)
  print(f"{model}: {n} graph_rewrite calls, sink sizes: "
        f"min={out['min']} p50={out['p50']} p90={out['p90']} p99={out['p99']} max={out['max']} mean={out['mean']:.0f}")
  print(f"  histogram: {out['histogram']}")
  print(f"  {out['pct_calls_le_32']:.0f}% of calls touch <=32 nodes; those are {out['pct_nodes_in_calls_le_32']:.0f}% of all node-visits")

if __name__ == "__main__":
  main()
