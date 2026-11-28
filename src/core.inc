; core.inc - math engine: kernels + forward pass (no UEFI dependencies except mp_init)
%include "asmbin_fmt.inc"
%include "runtime.inc"
section .text
%include "kernels_avx2.asm"
%include "elem_avx2.asm"
%include "mixers_avx2.asm"
%include "mp_dispatch.asm"
%include "forward.asm"
