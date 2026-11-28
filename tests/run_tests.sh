#!/bin/sh
# Native regression tests (Linux x86-64 with AVX2/FMA/F16C, nasm, gcc, python3). Run from the package root.
set -e
C="-O2 -mavx2 -mfma -mf16c"
nasm -f elf64 -I src/ tests/core_test.asm -o /tmp/core_test.o
gcc -O1 $C tests/test_kernels.c /tmp/core_test.o -o /tmp/t_kernels -lm 2>/dev/null && /tmp/t_kernels
gcc $C tests/test_fwd.c /tmp/core_test.o -o /tmp/t_fwd -lm 2>/dev/null && /tmp/t_fwd
gcc -O1 tests/pt_test.c /tmp/core_test.o -o /tmp/pt_test 2>/dev/null && (cd /tmp && cp "$OLDPWD/tests/pt_check.py" . && python3 pt_check.py)
# Optional: full application against a mock UEFI + 354 MB toy model (needs ~1 GB RAM, ~10 s to build the model)
#   nasm -f elf64 -I src/ tests/hosted.asm -o /tmp/hosted.o
#   gcc $C tests/test_host.c /tmp/hosted.o -o /tmp/t_host -lm && (cd /tmp && ./t_host build && ./t_host $'/tok hello world\r/top5 hello\r/quit\r')
