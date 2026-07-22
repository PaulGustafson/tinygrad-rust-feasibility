#!/usr/bin/env bash
# Thin shim so tinygrad's CPU backend (which invokes clang with clang-only flags)
# can use gcc. Strips --target=..., and handles `-o -` (gcc can't emit an object
# to stdout) by writing to a temp file and streaming it out.
args=()
out_stdout=0
tmpobj=""
while [ $# -gt 0 ]; do
  case "$1" in
    --target=*) ;;                       # gcc has no --target; native is x86_64 anyway
    -o)
      if [ "$2" = "-" ]; then
        out_stdout=1
        tmpobj="$(mktemp --suffix=.o)"
        args+=("-o" "$tmpobj")
      else
        args+=("-o" "$2")
      fi
      shift ;;
    *) args+=("$1") ;;
  esac
  shift
done
# tinygrad's CPU renderer emits clang's ext_vector_type(N); gcc uses vector_size
# in bytes. Rewrite `ext_vector_type(N)` -> `vector_size((N)*sizeof(<elem>))`.
# The typedef always names the element type: `typedef <elem> <name> __attribute__((...ext_vector_type(N)))`.
# Prologue: union-based reinterpret helpers for clang's __builtin_bit_cast (C++-only in gcc).
PROLOGUE='static inline float __tg_bc_float(unsigned int x){union{unsigned int i;float f;}u;u.i=x;return u.f;}
static inline int __tg_bc_int(float x){union{int i;float f;}u;u.f=x;return u.i;}
static inline unsigned int __tg_bc_uint(float x){union{unsigned int i;float f;}u;u.f=x;return u.i;}
'
xlate() {
  perl -pe 's/typedef\s+(\w+)\s+(\w+)\s+__attribute__\(\(.*?ext_vector_type\((\d+)\).*?\)\)\s*;/typedef $1 $2 __attribute__((vector_size(($3)*sizeof($1))));/g;
            s/__builtin_bit_cast\(float,/__tg_bc_float(/g;
            s/__builtin_bit_cast\(int,/__tg_bc_int(/g;
            s/__builtin_bit_cast\(unsigned int,/__tg_bc_uint(/g;'
}
if [ "$out_stdout" = "1" ]; then
  { printf '%s' "$PROLOGUE"; xlate; } | gcc "${args[@]}" || { rc=$?; rm -f "$tmpobj"; exit $rc; }
  cat "$tmpobj"; rm -f "$tmpobj"
else
  exec gcc "${args[@]}"
fi
