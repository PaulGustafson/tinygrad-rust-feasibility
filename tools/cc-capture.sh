#!/usr/bin/env bash
S=/tmp/claude-1001/-home-paulgustafson-code-tinygrad-rust/d26dcf22-e9f8-4603-8f93-9447e2c38026/scratchpad
tee "$S/last_kernel.c" | /home/paulgustafson/code/tinygrad_rust/tools/gcc-clangshim.sh "$@" 2>"$S/cc_err.txt"
rc=$?
echo "rc=$rc args=$*" >> "$S/cc_log.txt"
exit $rc
