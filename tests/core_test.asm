; core_test.asm - ELF object of the math engine for native tests (tests/*.c)
BITS 64
DEFAULT REL
%include "uefi.inc"
%include "core.inc"
%include "bpe.asm"
%include "pretok.asm"
global qwen35_forward_token, quantize_row_q8_0_avx2, matvec_q8_0_avx2, deltanet_step_head_avx2, vec_add_avx2
global dequant_row_q8_0_avx2, rmsnorm_avx2, swiglu_avx2, argmax_f32_avx2, exp_ymm0_avx2
global deltanet_conv_and_gates, deltanet_gated_norm, gqa_attention_step, pretok_next_len, pretok_encode
