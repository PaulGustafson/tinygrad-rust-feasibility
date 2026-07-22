"""Workload builders for the codexv3 feasibility study.

Each builder returns a tuple of Tensors whose graph is *unrealized*. The profiler
schedules + compiles them cold (CACHELEVEL=0, fresh process) without executing.

Workloads (per codexv3 step 1):
  synth   - small synthetic symbolic-heavy graph (index arithmetic on Variables)
  resnet  - ResNet-18 forward (one image)
  transformer - small transformer forward
  llama   - Llama-class single-token inference graph
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "tinygrad"))
from tinygrad import Tensor, nn
from tinygrad.uop.ops import UOp

def synth():
  # Symbolic-heavy tensor graph: the symbolic simplifier is exercised by index
  # arithmetic from movement ops (reshape with coprime factors -> divmod), arange,
  # cumsum (symbolic reductions), pad/shrink/flip, and gather. No kernel is large;
  # the cost is in folding index expressions, which is exactly the target regime.
  # depend on a runtime input so the graph cannot be constant-folded to a scalar,
  # but drive the *indexing* with arange/coprime reshapes so the symbolic simplifier
  # does real work folding index expressions.
  data = Tensor.empty(2*3*5*7)               # runtime input, 210 elts
  t = (data + Tensor.arange(2*3*5*7))        # runtime-dependent
  t = t.reshape(2, 3, 5, 7)
  t = t.permute(3, 1, 0, 2).reshape(6, 35)   # coprime factors force real divmod
  t = (t + t.sum(axis=0, keepdim=True)) * (t.sum(axis=1, keepdim=True) + 1)
  t = t.reshape(210).pad((3, 4)).shrink(((1, 215),)).flip(0)   # 214
  t = t.cumsum(0) % 13                        # symbolic reduction + mod
  idx = Tensor.arange(214) * 3 % 214          # gather permutation index
  gathered = t[idx]                           # gather -> index arithmetic
  out = gathered.reshape(2, 107).sum(axis=1).sum() + gathered.reshape(107, 2).sum(axis=0).sum()
  return (out,)

def resnet():
  from extra.models.resnet import ResNet18
  Tensor.training = False
  net = ResNet18(num_classes=1000)
  # don't download weights; random init is fine, we only compile the forward graph
  for p in nn.state.get_parameters(net):
    p.replace(Tensor.empty(*p.shape, dtype=p.dtype))
  x = Tensor.empty(1, 3, 224, 224)
  return (net(x),)

def transformer():
  from extra.models.transformer import Transformer
  Tensor.training = False
  # small transformer
  net = Transformer(syms=32, maxlen=16, layers=2, embed_dim=128, num_heads=4, ff_dim=256)
  for p in nn.state.get_parameters(net):
    if p.shape: p.replace(Tensor.empty(*p.shape, dtype=p.dtype))
  x = Tensor.empty(1, 16, dtype='int32')
  return (net.forward(x),)

def llama():
  import math
  from extra.models.llama import Transformer as LlamaTransformer
  Tensor.training = False
  # Llama-class, small dims for a tractable compile; prefill of a short prompt.
  # disable_kv_cache avoids the internal cache_kv.realize() during graph build;
  # temperature=nan makes forward() return raw logits (no sampling ops).
  net = LlamaTransformer(dim=512, hidden_dim=1376, n_heads=8, n_layers=4, norm_eps=1e-5,
                         vocab_size=32000, max_context=128, jit=False, disable_kv_cache=True)
  for p in nn.state.get_parameters(net):
    if p.shape: p.replace(Tensor.empty(*p.shape, dtype=p.dtype))
  tok = Tensor.empty(1, 8, dtype='int32')
  out = net.forward(tok, 0, math.nan, 0, 0, 0.0, 0.0)
  return (out,)

BUILDERS = {"synth": synth, "resnet": resnet, "transformer": transformer, "llama": llama}

if __name__ == "__main__":
  # quick self-test: build each and print sink toposort size (no compile)
  for name, fn in BUILDERS.items():
    try:
      outs = fn()
      n = len(outs[0].uop.toposort())
      print(f"{name:12s} ok  sink_uops={n}")
    except Exception as e:
      import traceback; traceback.print_exc()
      print(f"{name:12s} FAIL {type(e).__name__}: {e}")
