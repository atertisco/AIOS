; runtime.inc - RuntimeState: array of 8-byte pointers/values, 64-byte aligned buffers allocated by main
%define RT_X 0x00 ; float[1024] residual stream
%define RT_X_NORM 0x08 ; float[1024] RMSNorm output
%define RT_X_Q8 0x10 ; Q8_0[112] quantized activations (max 3584/32)
%define RT_ATTN_OUT 0x18 ; float[1024] mixer / FFN output
%define RT_QKVZ 0x20 ; float[8192] DeltaNet Q(2048)|K(2048)|V(2048)|Z(2048)
%define RT_BA 0x28 ; float[32] DeltaNet beta(16)|alpha(16)
%define RT_G_DECAY 0x30 ; float[16] computed exp(g_t)
%define RT_BETA_GATE 0x38 ; float[16] computed sigmoid(beta_t)
%define RT_MIX_O 0x40 ; float[2048] DeltaNet / GQA pre-out_proj buffer
%define RT_MLP_GATE 0x48 ; float[3584] SwiGLU gate buffer
%define RT_MLP_UP 0x50 ; float[3584] SwiGLU up buffer
%define RT_LOGITS 0x58 ; float[248320] final logits
%define RT_DN_STATES 0x60 ; 18 MiB (18 layers * 1 MiB) DeltaNet S matrices
%define RT_DN_CONV 0x68 ; 18 layers * conv1d(k=4) ring buffers
%define RT_GQA_KV_CACHE 0x70 ; 6 layers * static KV ring buffer
%define RT_NEED_LOGITS 0x78 ; qword: 0 = skip final norm + LM head (prefill)
%define RT_COUNT 16
