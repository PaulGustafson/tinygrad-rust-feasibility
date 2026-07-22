"""Aggregate phases (3-rep median) + matchstats into the codexv3 Amdahl table."""
import json, os, csv, statistics as st, collections

R = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS = ["synth", "resnet", "transformer", "llama"]
SYM_FILES = ("tinygrad/uop/symbolic.py", "tinygrad/uop/divandmod.py")

def median_phases():
  rows = collections.defaultdict(list)
  with open(os.path.join(R, "phases.reps.csv")) as f:
    for r in csv.DictReader(f): rows[r["model"]].append(r)
  out = {}
  for m, rs in rows.items():
    agg = {}
    for k in ["total_s","schedule_s","compile_s","cc_subproc_s","rewrite_self_s","remaining_s"]:
      agg[k] = st.median(float(r[k]) for r in rs)
    agg["cc_calls"] = int(rs[0]["cc_calls"]); agg["n_kernels"] = int(rs[0]["n_kernels"])
    agg["uop_miss"] = int(rs[0]["uop_miss"]); agg["uop_calls"] = int(rs[0]["uop_calls"])
    out[m] = agg
  return out

def load_matchstats():
  out = {}
  for m in MODELS:
    out[m] = json.load(open(os.path.join(R, f"{m}.matchstats.json")))
  return out

def sym_bucket(ms):
  fire = nonfire = tot = 0.0
  for r in ms["by_file"]:
    if r["file"] in SYM_FILES:
      fire += r["fire_s"]; nonfire += r["nonfire_s"]; tot += r["total_s"]
  return fire, nonfire, tot

def main():
  ph = median_phases(); ms = load_matchstats()
  lines = []
  def p(s=""): lines.append(s)

  p("# codexv3 Milestone 0 — Step 1: cold-compile Amdahl profile")
  p()
  p("Pinned tinygrad `9433790` (2026-07-21). Device=CPU, gcc via shim, CACHELEVEL=0, fresh process per run.")
  p("Phase numbers are medians of 3 reps. No kernel execution — schedule + compile only.")
  p()
  p("## A. Cold-compile wall-clock decomposition (clean run, median of 3)")
  p()
  p("| workload | total | kernel-compile (gcc) | rewrite engine (all rules+traversal) | remaining | #kernels | uops(unique/calls) |")
  p("|---|--:|--:|--:|--:|--:|--:|")
  for m in MODELS:
    a = ph[m]
    p(f"| {m} | {a['total_s']*1e3:.0f} ms | {a['cc_subproc_s']*1e3:.0f} ms ({100*a['cc_subproc_s']/a['total_s']:.0f}%) "
      f"| {a['rewrite_self_s']*1e3:.0f} ms ({100*a['rewrite_self_s']/a['total_s']:.0f}%) "
      f"| {a['remaining_s']*1e3:.0f} ms ({100*a['remaining_s']/a['total_s']:.1f}%) "
      f"| {a['n_kernels']} | {a['uop_miss']}/{a['uop_calls']} |")
  p()
  p("Note: gcc is slower than tinygrad's default clang; the kernel-compile share is an *upper* bound.")
  p("With a faster compiler the rewrite-engine share rises correspondingly.")
  p()
  p("## B. Symbolic-simplification attribution (symbolic.py + divandmod.py rules)")
  p()
  p("From `TRACK_MATCH_STATS`, per-rule, attributed by rule source file. `fire_s` = time")
  p("executing successful symbolic rewrites (clean floor). `fire+nonfire` = fire plus all")
  p("failed-attempt / early-reject cost, i.e. the Python matcher cost a native matcher could attack.")
  p()
  p("| workload | sym fire_s | sym fire+nonfire | sym attempts | sym fires | floor % of total | ceiling % of total |")
  p("|---|--:|--:|--:|--:|--:|--:|")
  amdahl = {}
  for m in MODELS:
    fire, nonfire, tot = sym_bucket(ms[m])
    total = ph[m]["total_s"]
    # attempts/fires for symbolic files
    att = sum(r["attempt"] for r in ms[m]["by_file"] if r["file"] in SYM_FILES)
    fr = sum(r["fire"] for r in ms[m]["by_file"] if r["file"] in SYM_FILES)
    floor = fire / total; ceil = tot / total
    amdahl[m] = (floor, ceil)
    p(f"| {m} | {fire*1e3:.0f} ms | {tot*1e3:.0f} ms | {att:,} | {fr:,} | {100*floor:.1f}% | {100*ceil:.1f}% |")
  p()
  p("(Ceiling %% uses an instrumented numerator over a clean denominator, so it over-states; treat as a loose upper bound.)")
  p()
  p("## C. Amdahl 'maximum possible total gain' table (the codexv3 deliverable)")
  p()
  p("Shares of clean cold-compile latency. 'Symbolic rewrite' = symbolic.py+divandmod.py (ceiling est).")
  p("'Other rewrites' = rewrite engine minus symbolic. 'Scheduling' folded into rewrites (all scheduling")
  p("is graph_rewrite here). Max gain = share (a perfect native port of that component drives it to ~0).")
  p()
  p("| workload | Symbolic rewrite | Other rewrites | Kernel compilation | Remaining | → max gain from *symbolic* |")
  p("|---|--:|--:|--:|--:|--:|")
  for m in MODELS:
    a = ph[m]; total = a["total_s"]
    _, sym_ceil = amdahl[m]
    sym_share = sym_ceil                      # ceiling estimate of symbolic
    rew_share = a["rewrite_self_s"]/total
    other_rew = max(rew_share - sym_share, 0)
    cc_share = a["cc_subproc_s"]/total
    rem = max(1 - sym_share - other_rew - cc_share, 0)
    p(f"| {m} | {100*sym_share:.0f}% | {100*other_rew:.0f}% | {100*cc_share:.0f}% | {100*rem:.0f}% | **≤{100*sym_share:.0f}%** |")
  p()
  p("## D. Rule-surface size (step 2 headline)")
  p()
  p("| workload | rules present | rules fired | total attempts | total fires | attempts/fire | attempts/unique-uop |")
  p("|---|--:|--:|--:|--:|--:|--:|")
  for m in MODELS:
    d = ms[m]; uop = ph[m]["uop_miss"]
    p(f"| {m} | {d['n_rules_total']} | {d['n_rules_fired']} | {d['total_attempts']:,} | {d['total_fires']:,} "
      f"| {d['total_attempts']/max(d['total_fires'],1):.1f} | {d['total_attempts']/max(uop,1):.1f} |")
  p()
  txt = "\n".join(lines)
  with open(os.path.join(R, "..", "report", "step1_amdahl.md"), "w") as f: f.write(txt)
  print(txt)

if __name__ == "__main__":
  main()
