"""Cold-compile profiler for the codexv3 feasibility study (step 1 + step 2 data).

Usage:  DEV=CPU CACHELEVEL=0 CC=.../gcc-clangshim.sh python3 bench/profile_compile.py <model> <mode>
  mode=phases     : low-overhead. Total wall + per-rewrite-name self-time + compiler
                    subprocess time + UOp construction counts. Writes results/<model>.phases.json
  mode=matchstats : TRACK_MATCH_STATS=1. Per-UPat [fire,attempt,nonfire_t,fire_t] bucketed by
                    rule source file. Writes results/<model>.matchstats.json

Cold compile = Tensor.schedule_linear(...) [Callify+Schedule] then compile_linear(...)
[BEAM + per-kernel codegen/render + Compiler.compile], no execution.
"""
import sys, os, json, time, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "tinygrad"))
sys.path.insert(0, os.path.dirname(__file__))

def build(model):
  import models
  return models.BUILDERS[model]()

# ------------------------------------------------------------------ phases mode
def run_phases(model):
  import tinygrad.uop.ops as ops
  from tinygrad import Tensor, Device
  from tinygrad.engine.realize import compile_linear

  outs = build(model)
  dev = Device[Device.DEFAULT]

  # --- wrap graph_rewrite in every module that imported it, computing exclusive self-time
  orig_gr = ops.graph_rewrite
  name_self = collections.defaultdict(float)     # name -> exclusive self seconds
  name_incl = collections.defaultdict(float)     # name -> inclusive seconds (top-level frames only)
  name_calls = collections.defaultdict(int)
  stack = []  # list of [start, child_time]

  def wrapped_gr(sink, pm, *a, **k):
    nm = str(k.get("name", None) or getattr(pm, "_dbg_name", None) or "unnamed")
    frame = [time.perf_counter(), 0.0]
    stack.append(frame)
    try:
      return orig_gr(sink, pm, *a, **k)
    finally:
      elapsed = time.perf_counter() - frame[0]
      self_t = elapsed - frame[1]
      stack.pop()
      name_self[nm] += self_t
      name_calls[nm] += 1
      if stack:
        stack[-1][1] += elapsed   # count full child inclusive against parent's child_time
      else:
        name_incl[nm] += elapsed
  # patch every binding
  patched = 0
  for mod in list(sys.modules.values()):
    if mod is None: continue
    try:
      if getattr(mod, "graph_rewrite", None) is orig_gr:
        setattr(mod, "graph_rewrite", wrapped_gr); patched += 1
    except Exception: pass

  # --- wrap the compiler subprocess
  comp = dev.compiler
  orig_compile = comp.compile
  comp_stat = [0.0, 0, 0]  # time, calls, bytes
  def wrapped_compile(src):
    st = time.perf_counter()
    r = orig_compile(src)
    dt = time.perf_counter() - st
    comp_stat[0] += dt; comp_stat[1] += 1; comp_stat[2] += len(r)
    # charge compiler time as a child of the enclosing rewrite frame so it is
    # excluded from rewrite self-time
    if stack: stack[-1][1] += dt
    return r
  comp.compile = wrapped_compile

  # --- count UOp constructions (cache hits + misses)
  from tinygrad.uop.ops import UOpMetaClass
  orig_call = UOpMetaClass.__call__
  uop_stat = [0, 0]  # total calls, cache misses (new objects)
  cache = UOpMetaClass.ucache
  def counting_call(cls, op, dtype=None, src=tuple(), arg=None, tag=None, metadata=None, _buffer=None):
    uop_stat[0] += 1
    before = len(cache)
    r = orig_call(cls, op, dtype, src, arg, tag, metadata, _buffer)
    if len(cache) != before: uop_stat[1] += 1
    return r
  UOpMetaClass.__call__ = counting_call

  # ------------- measure cold compile
  import gc; gc.disable()
  t0 = time.perf_counter()
  linear = Tensor.schedule_linear(*outs)
  t1 = time.perf_counter()
  compiled = compile_linear(linear)
  t2 = time.perf_counter()
  gc.enable()

  UOpMetaClass.__call__ = orig_call
  comp.compile = orig_compile

  total = t2 - t0
  rewrite_self_total = sum(name_self.values())

  # graph-structure metrics (step 2): measured on the scheduled `linear` (pre-codegen)
  # and the biggest single kernel AST, which is what the rewrite engine actually chews on.
  def dag_metrics(root):
    nodes = list(root.toposort())
    n = len(nodes)
    edges = sum(len(u.src) for u in nodes)
    # sharing ratio: how many times nodes are referenced as a src vs unique nodes
    return {"nodes": n, "edges": edges, "sharing_ratio": edges / max(n, 1)}
  linear_dag = dag_metrics(linear)
  kernel_dags = []
  for call in compiled.src:
    try:
      ast = call.src[1] if len(call.src) > 1 else call
      kernel_dags.append(dag_metrics(ast))
    except Exception: pass
  max_kernel = max(kernel_dags, key=lambda d: d["nodes"]) if kernel_dags else {"nodes": 0, "edges": 0, "sharing_ratio": 0}
  result = {
    "model": model, "mode": "phases",
    "total_compile_s": total,
    "schedule_linear_s": t1 - t0,
    "compile_linear_s": t2 - t1,
    "compiler_subprocess_s": comp_stat[0],
    "compiler_calls": comp_stat[1],
    "compiler_bytes": comp_stat[2],
    "rewrite_self_total_s": rewrite_self_total,
    "uop_construct_calls": uop_stat[0],
    "uop_construct_misses": uop_stat[1],
    "remaining_s": total - rewrite_self_total - comp_stat[0],
    "n_kernels": len(compiled.src),
    "linear_dag": linear_dag,
    "max_kernel_dag": max_kernel,
    "n_kernel_asts": len(kernel_dags),
    "graph_rewrite_patched_modules": patched,
    "by_name_self_s": dict(sorted(name_self.items(), key=lambda x: -x[1])),
    "by_name_calls": dict(name_calls),
    "by_name_incl_toplevel_s": dict(sorted(name_incl.items(), key=lambda x: -x[1])),
  }
  return result

# -------------------------------------------------------------- matchstats mode
def run_matchstats(model):
  os.environ["TRACK_MATCH_STATS"] = "1"
  import tinygrad.uop.ops as ops
  from tinygrad import Tensor
  from tinygrad.engine.realize import compile_linear
  ops.TRACK_MATCH_STATS.value = 1

  outs = build(model)
  import gc; gc.disable()
  t0 = time.perf_counter()
  linear = Tensor.schedule_linear(*outs)
  compiled = compile_linear(linear)
  total = time.perf_counter() - t0
  gc.enable()

  # bucket match_stats by rule source file
  rows = []
  for upat, v in ops.match_stats.items():
    fire, attempt, nonfire_t, fire_t = v
    loc = upat.location  # (file, line)
    rows.append({
      "file": loc[0].replace(os.path.dirname(ops.__file__).rsplit("tinygrad",1)[0], ""),
      "line": loc[1], "fire": fire, "attempt": attempt,
      "nonfire_s": nonfire_t, "fire_s": fire_t, "total_s": nonfire_t + fire_t,
    })
  rows.sort(key=lambda r: -r["total_s"])
  # per-file buckets
  buckets = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])  # fire, attempt, nonfire, fire_t
  for r in rows:
    b = buckets[r["file"]]
    b[0] += r["fire"]; b[1] += r["attempt"]; b[2] += r["nonfire_s"]; b[3] += r["fire_s"]
  file_rows = [{"file": f, "fire": b[0], "attempt": b[1], "nonfire_s": b[2], "fire_s": b[3],
                "total_s": b[2] + b[3]} for f, b in buckets.items()]
  file_rows.sort(key=lambda r: -r["total_s"])
  matcher_total = sum(r["total_s"] for r in rows)
  total_attempts = sum(r["attempt"] for r in rows)
  total_fires = sum(r["fire"] for r in rows)
  # deflate per-attempt timer overhead (~2 perf_counter calls/attempt, measured ~100ns each)
  timer_ns = float(os.environ.get("TIMER_NS", "100"))
  overhead_s = total_attempts * 2 * timer_ns * 1e-9
  return {
    "model": model, "mode": "matchstats",
    "instrumented_total_compile_s": total,
    "matcher_total_s": matcher_total,
    "matcher_total_deflated_s": matcher_total - overhead_s,
    "est_timer_overhead_s": overhead_s,
    "total_attempts": total_attempts,
    "total_fires": total_fires,
    "n_rules_total": len(rows),
    "n_rules_fired": sum(1 for r in rows if r["fire"] > 0),
    "by_file": file_rows,
    "top_rules": rows[:40],
  }

if __name__ == "__main__":
  model, mode = sys.argv[1], sys.argv[2]
  res = run_phases(model) if mode == "phases" else run_matchstats(model)
  outdir = os.path.join(os.path.dirname(__file__), "..", "results")
  os.makedirs(outdir, exist_ok=True)
  path = os.path.join(outdir, f"{model}.{mode}.json")
  with open(path, "w") as f: json.dump(res, f, indent=2)
  print(f"wrote {path}")
  # append key scalars to a CSV for median-over-reps aggregation
  csv = os.path.join(outdir, f"{mode}.reps.csv")
  new = not os.path.exists(csv)
  with open(csv, "a") as f:
    if mode == "phases":
      if new: f.write("model,total_s,schedule_s,compile_s,cc_subproc_s,cc_calls,rewrite_self_s,remaining_s,uop_miss,uop_calls,n_kernels\n")
      f.write(f"{model},{res['total_compile_s']:.4f},{res['schedule_linear_s']:.4f},{res['compile_linear_s']:.4f},"
              f"{res['compiler_subprocess_s']:.4f},{res['compiler_calls']},{res['rewrite_self_total_s']:.4f},"
              f"{res['remaining_s']:.4f},{res['uop_construct_misses']},{res['uop_construct_calls']},{res['n_kernels']}\n")
    else:
      if new: f.write("model,instr_total_s,matcher_total_s,matcher_deflated_s,total_attempts,total_fires,n_fired,n_total\n")
      f.write(f"{model},{res['instrumented_total_compile_s']:.4f},{res['matcher_total_s']:.4f},{res['matcher_total_deflated_s']:.4f},"
              f"{res['total_attempts']},{res['total_fires']},{res['n_rules_fired']},{res['n_rules_total']}\n")
  # brief console summary
  if mode == "phases":
    print(f"  total={res['total_compile_s']*1e3:.1f}ms  sched={res['schedule_linear_s']*1e3:.1f}ms "
          f"compile={res['compile_linear_s']*1e3:.1f}ms  cc_subproc={res['compiler_subprocess_s']*1e3:.1f}ms"
          f"({res['compiler_calls']}k)  rewrite_self={res['rewrite_self_total_s']*1e3:.1f}ms "
          f"remaining={res['remaining_s']*1e3:.1f}ms  uops={res['uop_construct_misses']}/{res['uop_construct_calls']}")
  else:
    print(f"  instr_total={res['instrumented_total_compile_s']*1e3:.1f}ms  matcher_total={res['matcher_total_s']*1e3:.1f}ms "
          f"rules={res['n_rules_fired']}/{res['n_rules_total']}")
