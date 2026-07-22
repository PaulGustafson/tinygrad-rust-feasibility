"""Step 2: classify the symbolic rule surface + arg-type frequency (NativeArg derivation).

Classifies every rule in the `sym` PatternMatcher (symbolic.py + divandmod.py + helpers)
by inspecting its replacement function source, then joins with observed match_stats
(cost, attempts, fires) from a real compile. Also walks representative graphs to build an
(operation, arg-python-type) frequency table used to derive NativeArg.

Run:  DEV=CPU CACHELEVEL=0 CC=... python3 bench/classify_rules.py
Writes results/step2_classification.json and report/step2_rules.md
"""
import sys, os, json, inspect, collections, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "tinygrad"))
sys.path.insert(0, os.path.dirname(__file__))
os.environ["TRACK_MATCH_STATS"] = "1"

import tinygrad.uop.ops as ops
from tinygrad.uop.ops import Ops
import tinygrad.uop.symbolic as symmod

# ---- classification heuristics ---------------------------------------------
# tokens signalling the replacement needs the full engine / bounds analysis / whole-graph
ENGINE_REENTRY = ("substitute", ".simplify(", ".rewrite(", "graph_rewrite")
BOUNDS = ("vmin", "vmax", ".overflows(", "const_factor", ".divides(")
WHOLEGRAPH = ("backward_slice", "toposort", ".ranges", "op_in_backward_slice", "backward_slice_with_self")
STDLIB = ("struct.", "math.log2", "math.ceil", "math.floor", "math.isnan", "math.isinf", "xpow")
HELPERCALL = re.compile(r"\b(fold_const_alu|simplify_pow|fold_bitcast|fold_add_divmod_recombine|lt_folding|"
                        r"canonicalize_simplex|reduce_mul_chain|uop_given_valid|simplify_valid|where_on_load|"
                        r"gated_given_valid|drop_and_clauses|div_and_mod_symbolic|_quotient_base|parse_valid|"
                        r"mop_cleanup|const_arg|exec_alu)\b")
CONDITIONAL = (" if ", "\n  if ", "else", " and ", " or ")

def classify(src: str) -> str:
  s = src
  if any(t in s for t in ENGINE_REENTRY): return "python_dependent"   # re-enters rewriter/substitute
  if any(t in s for t in WHOLEGRAPH):     return "python_dependent"   # needs whole-graph analysis
  if any(t in s for t in STDLIB):         return "native_handwritten" # transcendental/bit tricks; portable but custom
  if any(t in s for t in BOUNDS):         return "native_handwritten" # symbolic bounds; portable (vmin/vmax are computable)
  if HELPERCALL.search(s):                return "native_handwritten" # calls an arithmetic helper
  if any(t in s for t in CONDITIONAL):    return "declarative_guard"  # structural + arithmetic/type predicate
  return "declarative"                                               # pure structural replacement

def rule_source(fxn):
  try: return inspect.getsource(fxn)
  except Exception: return "<lambda>"

def main():
  # --- classify every rule in `sym`
  pm = symmod.sym
  rules = []
  for upat, fxn in pm.patterns:
    src = rule_source(fxn)
    loc = getattr(upat, "location", ("?", 0))
    cls = classify(src)
    ops_of_rule = upat.op if upat.op is not None else ()
    rules.append({"loc": f"{os.path.basename(loc[0])}:{loc[1]}", "file": os.path.basename(loc[0]),
                  "ops": sorted(str(o) for o in ops_of_rule)[:6], "cls": cls,
                  "src_head": src.strip().split("\n")[0][:100], "_upat": upat})

  # --- run a real compile to populate match_stats, join by UPat identity
  import models
  from tinygrad import Tensor
  from tinygrad.engine.realize import compile_linear
  ops.TRACK_MATCH_STATS.value = 1
  # use resnet (most rule activity) + synth (symbolic-heavy)
  stats = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
  for m in ("resnet", "synth", "transformer", "llama"):
    ops.match_stats.clear()
    outs = models.BUILDERS[m]()
    compile_linear(Tensor.schedule_linear(*outs))
    for upat, v in ops.match_stats.items():
      s = stats[id(upat)]
      s[0] += v[0]; s[1] += v[1]; s[2] += v[2]; s[3] += v[3]

  for r in rules:
    s = stats.get(id(r["_upat"]), [0, 0, 0.0, 0.0])
    r["fire"], r["attempt"], r["time_s"] = s[0], s[1], s[2] + s[3]
    del r["_upat"]

  # --- summaries
  by_cls = collections.defaultdict(lambda: {"n": 0, "fire": 0, "attempt": 0, "time_s": 0.0})
  for r in rules:
    c = by_cls[r["cls"]]
    c["n"] += 1; c["fire"] += r["fire"]; c["attempt"] += r["attempt"]; c["time_s"] += r["time_s"]
  total_time = sum(r["time_s"] for r in rules) or 1
  total_fire = sum(r["fire"] for r in rules) or 1

  rules_sorted = sorted(rules, key=lambda r: -r["time_s"])
  # what fraction of cost is in the top-K rules?
  cum = 0.0; k80 = 0
  for i, r in enumerate(rules_sorted):
    cum += r["time_s"]
    if cum >= 0.8 * total_time: k80 = i + 1; break

  out = {
    "n_rules": len(rules),
    "by_class": {k: {**v, "pct_time": 100 * v["time_s"] / total_time, "pct_fire": 100 * v["fire"] / total_fire}
                 for k, v in sorted(by_cls.items(), key=lambda x: -x[1]["time_s"])},
    "rules_for_80pct_cost": k80,
    "top_rules": [{k: r[k] for k in ("loc", "cls", "fire", "attempt", "time_s", "src_head")} for r in rules_sorted[:30]],
    "all_rules": [{k: r[k] for k in ("loc", "cls", "fire", "attempt", "time_s", "src_head")} for r in rules_sorted],
  }
  os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
  json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "step2_classification.json"), "w"), indent=2)

  # console
  print(f"symbolic `sym` matcher: {len(rules)} rules")
  print(f"{'class':22s} {'#rules':>6s} {'%time':>7s} {'%fires':>7s} {'fires':>9s} {'attempts':>10s}")
  for k, v in out["by_class"].items():
    print(f"{k:22s} {v['n']:6d} {v['pct_time']:6.1f}% {v['pct_fire']:6.1f}% {v['fire']:9d} {v['attempt']:10d}")
  print(f"\n{out['rules_for_80pct_cost']} of {len(rules)} rules account for 80% of symbolic-matcher cost")
  print("\nTop 12 rules by cost:")
  for r in out["top_rules"][:12]:
    print(f"  {r['time_s']*1e3:7.1f}ms fire={r['fire']:7d} att={r['attempt']:8d} [{r['cls']:18s}] {r['loc']:20s} {r['src_head'][:60]}")

if __name__ == "__main__":
  main()
