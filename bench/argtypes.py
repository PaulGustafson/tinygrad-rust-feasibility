"""Step 2: derive NativeArg from observed arg types.

Walks representative graphs (scheduled linear + every kernel AST) for each workload and
tabulates, per operation, the python type + structural shape + hashability of `uop.arg`.
This is the empirical basis for the Rust NativeArg enum (do not design it a priori).

Run: DEV=CPU CACHELEVEL=0 CC=... python3 bench/argtypes.py
"""
import sys, os, json, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "tinygrad"))
sys.path.insert(0, os.path.dirname(__file__))
from tinygrad import Tensor
from tinygrad.uop.ops import Ops
from tinygrad.engine.realize import compile_linear
import models

def arg_shape(a):
  """A compact structural descriptor of an arg value."""
  if a is None: return "None"
  if isinstance(a, bool): return "bool"
  if isinstance(a, int): return "int"
  if isinstance(a, float): return "float"
  if isinstance(a, str): return "str"
  if isinstance(a, tuple):
    if len(a) == 0: return "tuple[]"
    inner = collections.Counter(arg_shape(x) for x in a)
    if len(inner) == 1: return f"tuple[{next(iter(inner))} x{len(a)}]"
    return "tuple[mixed]"
  return type(a).__name__

def hashable(a):
  try: hash(a); return True
  except Exception: return False

import enum as _enum
def opaque(a):
  """Is this arg an opaque Python object the Rust side could not represent structurally?"""
  if a is None or isinstance(a, (bool, int, float, str, tuple)):
    # tuples of the same are structural; check recursively
    if isinstance(a, tuple): return any(opaque(x) for x in a)
    return False
  if isinstance(a, _enum.Enum): return False   # Ops/AxisType/AddrSpace/... -> Rust enum
  # dtype-like and structured records -> representable as Rust structs
  tn = type(a).__name__
  if tn in ("DType", "PtrDType", "ImageDType", "Ops", "KernelInfo", "ProgramInfo", "AddrSpace",
            "ParamArg", "CallInfo", "Metadata", "Estimates", "InvalidType"): return False
  return True

def walk(models_list):
  # (op, argtype_name) -> count ; (op) -> {shape: count} ; opaque counter
  by_op_type = collections.Counter()
  by_op_shape = collections.defaultdict(collections.Counter)
  total = 0; n_opaque = 0; n_nonhash = 0
  opaque_examples = collections.Counter()
  seen = set()
  def visit_graph(root):
    nonlocal total, n_opaque, n_nonhash
    for u in root.toposort():
      if id(u) in seen: continue
      seen.add(id(u))
      a = u.arg
      op = str(u.op)
      total += 1
      by_op_type[(op, type(a).__name__)] += 1
      by_op_shape[op][arg_shape(a)] += 1
      if opaque(a): n_opaque += 1; opaque_examples[(op, type(a).__name__)] += 1
      if not hashable(a): n_nonhash += 1
  for m in models_list:
    outs = models.BUILDERS[m]()
    linear = Tensor.schedule_linear(*outs)
    visit_graph(linear)
    compiled = compile_linear(linear)
    for call in compiled.src:
      try: visit_graph(call.src[1] if len(call.src) > 1 else call)
      except Exception: pass
  return by_op_type, by_op_shape, total, n_opaque, n_nonhash, opaque_examples

def main():
  by_op_type, by_op_shape, total, n_opaque, n_nonhash, opaque_ex = walk(["synth","resnet","transformer","llama"])
  # arg-python-type frequency
  type_freq = collections.Counter()
  for (op, tn), c in by_op_type.items(): type_freq[tn] += c
  out = {
    "total_uops_walked": total,
    "opaque_arg_uops": n_opaque, "opaque_pct": 100*n_opaque/max(total,1),
    "representable_pct": 100*(total-n_opaque)/max(total,1),
    "nonhashable_arg_uops": n_nonhash,
    "arg_type_frequency": dict(type_freq.most_common()),
    "opaque_examples": {f"{op}:{tn}": c for (op, tn), c in opaque_ex.most_common(20)},
    "arg_shape_by_op": {op: dict(sh.most_common(6)) for op, sh in sorted(by_op_shape.items())},
  }
  json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "step2_argtypes.json"), "w"), indent=2)
  print(f"walked {total} unique uops across 4 workloads")
  print(f"representable without opaque Python objects: {out['representable_pct']:.2f}%  (opaque: {n_opaque}, {out['opaque_pct']:.2f}%)")
  print(f"non-hashable args: {n_nonhash}")
  print("\narg python-type frequency:")
  for tn, c in type_freq.most_common(): print(f"  {c:8d} {100*c/total:5.1f}%  {tn}")
  if opaque_ex:
    print("\nopaque arg examples (op:type -> count):")
    for (op, tn), c in opaque_ex.most_common(10): print(f"  {c:6d}  {op}  {tn}")

if __name__ == "__main__":
  main()
