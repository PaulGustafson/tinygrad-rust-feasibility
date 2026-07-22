// Minimal PyO3 bridge for the codexv3 no-op conversion-tax benchmark.
// Python UOp DAG -> Rust arena -> unchanged Python UOp DAG.
//
// NativeArg is derived from the observed arg vocabulary (step 2): None/Bool/Int/Float/IntTuple
// cover the symbolic-relevant ops; everything else (dtype, records, enums, str) is held as an
// interned Python reference (the realistic "sidecar" representation).

use pyo3::prelude::*;
use pyo3::types::{PyTuple, PyList, PyInt, PyFloat, PyBool, PyNone};
use std::collections::HashMap;

enum NativeArg {
    None_,
    Bool(bool),
    Int(i64),
    Float(u64),          // f64 bits, for exact structural fidelity
    IntTuple(Vec<i64>),
    Opaque(PyObject),    // dtype / KernelInfo / Ops-enum / str / mixed tuple
}

struct Node {
    op: PyObject,        // Ops enum member (interned) — kept for exact rebuild
    dtype: PyObject,     // interned dtype object
    src: Vec<u32>,       // arena indices
    arg: NativeArg,
    tag: PyObject,       // usually None
    orig: PyObject,      // original Python node (for the sidecar/preserve variant)
}

#[pyclass]
struct Arena {
    nodes: Vec<Node>,
    root: u32,
}

fn encode_arg(a: &Bound<'_, PyAny>) -> PyResult<NativeArg> {
    if a.is_none() { return Ok(NativeArg::None_); }
    // bool must be checked before int (bool is subclass of int)
    if let Ok(b) = a.downcast::<PyBool>() { return Ok(NativeArg::Bool(b.is_true())); }
    if a.downcast::<PyInt>().is_ok() { return Ok(NativeArg::Int(a.extract::<i64>()?)); }
    if a.downcast::<PyFloat>().is_ok() { return Ok(NativeArg::Float(a.extract::<f64>()?.to_bits())); }
    if let Ok(t) = a.downcast::<PyTuple>() {
        // int-tuple fast path (shapes, strides); otherwise opaque
        let mut v = Vec::with_capacity(t.len());
        let mut all_int = true;
        for item in t.iter() {
            if item.downcast::<PyBool>().is_ok() { all_int = false; break; }
            if let Ok(i) = item.extract::<i64>() { v.push(i); } else { all_int = false; break; }
        }
        if all_int { return Ok(NativeArg::IntTuple(v)); }
    }
    Ok(NativeArg::Opaque(a.clone().unbind()))
}

fn decode_arg<'py>(py: Python<'py>, a: &NativeArg) -> PyResult<Bound<'py, PyAny>> {
    Ok(match a {
        NativeArg::None_ => PyNone::get(py).to_owned().into_any(),
        NativeArg::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        NativeArg::Int(i) => i.into_pyobject(py)?.into_any(),
        NativeArg::Float(bits) => f64::from_bits(*bits).into_pyobject(py)?.into_any(),
        NativeArg::IntTuple(v) => PyTuple::new(py, v)?.into_any(),
        NativeArg::Opaque(o) => o.bind(py).clone(),
    })
}

// Walk a Python UOp DAG and build the arena (iterative post-order via explicit stack).
fn build_arena(py: Python<'_>, sink: &Bound<'_, PyAny>, decode_args: bool) -> PyResult<Arena> {
    let mut nodes: Vec<Node> = Vec::new();
    let mut index: HashMap<usize, u32> = HashMap::new();
    // stack of (node, children_pushed)
    let mut stack: Vec<(Py<PyAny>, bool)> = vec![(sink.clone().unbind(), false)];
    while let Some((nd, processed)) = stack.pop() {
        let b = nd.bind(py);
        let key = b.as_ptr() as usize;
        if index.contains_key(&key) { continue; }
        let src = b.getattr("src")?;
        let src_tuple = src.downcast::<PyTuple>()?;
        if !processed {
            stack.push((nd.clone_ref(py), true));
            for child in src_tuple.iter() {
                let ck = child.as_ptr() as usize;
                if !index.contains_key(&ck) { stack.push((child.unbind(), false)); }
            }
        } else {
            if index.contains_key(&key) { continue; }
            let mut src_idx = Vec::with_capacity(src_tuple.len());
            for child in src_tuple.iter() {
                src_idx.push(*index.get(&(child.as_ptr() as usize)).unwrap());
            }
            let arg_obj = b.getattr("arg")?;
            let arg = if decode_args { encode_arg(&arg_obj)? } else { NativeArg::Opaque(arg_obj.unbind()) };
            let idx = nodes.len() as u32;
            nodes.push(Node {
                op: b.getattr("op")?.unbind(),
                dtype: b.getattr("dtype")?.unbind(),
                src: src_idx,
                arg,
                tag: b.getattr("tag")?.unbind(),
                orig: nd.clone_ref(py),
            });
            index.insert(key, idx);
        }
    }
    let root = *index.get(&(sink.as_ptr() as usize)).unwrap();
    Ok(Arena { nodes, root })
}

// Reconstruct the Python DAG from the arena by calling the UOp constructor in topo order.
fn rebuild<'py>(py: Python<'py>, arena: &Arena, uop_cls: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let mut built: Vec<Option<Py<PyAny>>> = Vec::with_capacity(arena.nodes.len());
    for _ in 0..arena.nodes.len() { built.push(None); }
    for (i, n) in arena.nodes.iter().enumerate() {
        let src_objs: Vec<Bound<'py, PyAny>> = n.src.iter()
            .map(|&s| built[s as usize].as_ref().unwrap().bind(py).clone()).collect();
        let src_tuple = PyTuple::new(py, &src_objs)?;
        let arg = decode_arg(py, &n.arg)?;
        // UOp(op, dtype, src, arg, tag)
        let obj = uop_cls.call1((n.op.bind(py), n.dtype.bind(py), src_tuple, arg, n.tag.bind(py)))?;
        built[i] = Some(obj.unbind());
    }
    Ok(built[arena.root as usize].as_ref().unwrap().bind(py).clone())
}

#[pymethods]
impl Arena {
    fn n_nodes(&self) -> usize { self.nodes.len() }
    // resident no-op native pass: touch every node's structure n times (no Python crossing).
    fn resident_noop(&self, iters: usize) -> u64 {
        let mut acc: u64 = 0;
        for _ in 0..iters {
            for n in &self.nodes {
                acc = acc.wrapping_add(n.src.len() as u64);
                acc = acc.wrapping_add(match &n.arg {
                    NativeArg::Int(i) => *i as u64,
                    NativeArg::Float(b) => *b,
                    NativeArg::IntTuple(v) => v.len() as u64,
                    _ => 1,
                });
            }
        }
        acc
    }
    // Rust -> Python reconstruction from a resident arena.
    fn to_python<'py>(&self, py: Python<'py>, uop_cls: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        rebuild(py, self, uop_cls)
    }
    // "preserve Python nodes" reconstruction: just return the original interned root (no rebuild).
    fn to_python_sidecar<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.nodes[self.root as usize].orig.bind(py).clone()
    }
    fn bytes_estimate(&self) -> usize {
        // rough resident footprint per node
        self.nodes.iter().map(|n| {
            std::mem::size_of::<Node>() + n.src.len()*4 + match &n.arg {
                NativeArg::IntTuple(v) => v.len()*8, _ => 0 }
        }).sum()
    }
}

// ---- module-level entry points ----
#[pyfunction]
fn to_rust(py: Python<'_>, sink: &Bound<'_, PyAny>) -> PyResult<Arena> {
    build_arena(py, sink, true)
}
#[pyfunction]
fn to_rust_sidecar(py: Python<'_>, sink: &Bound<'_, PyAny>) -> PyResult<Arena> {
    build_arena(py, sink, false)
}
#[pyfunction]
fn round_trip<'py>(py: Python<'py>, sink: &Bound<'py, PyAny>, uop_cls: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let arena = build_arena(py, sink, true)?;
    rebuild(py, &arena, uop_cls)
}

#[pymodule]
fn uop_bridge(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(to_rust, m)?)?;
    m.add_function(wrap_pyfunction!(to_rust_sidecar, m)?)?;
    m.add_function(wrap_pyfunction!(round_trip, m)?)?;
    m.add_class::<Arena>()?;
    Ok(())
}
