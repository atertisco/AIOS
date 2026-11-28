; =============================================================================
; forward.asm — 24-Layer Hybrid Qwen 3.5 0.8B Token Forward Pass
; Requires: asmbin_fmt.inc, kernels_avx2.asm, mp_dispatch.asm
; =============================================================================
; RuntimeState layout (pre-allocated static arena; all buffers 64-byte aligned)
; -----------------------------------------------------------------------------
; qwen35_forward_token: Run 1 autoregressive step -> greedy next token ID
; IN: RCX = asmbin_base
; RDX = RuntimeState*
; R8D = token_id (uint32_t)
; R9D = pos (uint32_t, sequence position)
; OUT: EAX = next_token_id (uint32_t)
; -----------------------------------------------------------------------------
qwen35_forward_token:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 0x48 ; 16-byte aligned; shadow + 3 stack args
mov r12, rcx ; R12 = asmbin_base
mov r13, rdx ; R13 = RuntimeState*
mov ebp, r9d ; EBP = pos
; --- 1. Embedding Lookup: dequantize row[token_id] -> RT_X ---------------
; Row byte offset = token_id * (32 blocks * 34 bytes) = token_id * 1088
mov eax, r8d
imul rax, 1088
add rax, [r12 + HDR_OFF_EMBED_Q8]
add rax, r12
mov rcx, rax ; src: Q8_0[32]
mov rdx, [r13 + RT_X] ; dst: float[1024]
mov r8d, 32 ; n_blocks
call dequant_row_q8_0_avx2
; --- 2. Main 24-Layer Hybrid Loop ----------------------------------------
xor r14d, r14d ; R14 = layer_idx (0..23)
xor esi, esi ; RSI = dn_layer_idx (0..17)
xor edi, edi ; RDI = gqa_layer_idx (0..5)
.layer_loop:
; RBX = &LayerDesc[layer_idx] (128 bytes each -> layer_idx << 7)
mov rbx, r14
shl rbx, 7
add rbx, [r12 + HDR_OFF_LAYER_DESCS]
add rbx, r12
; Input RMSNorm -> RT_X_NORM, then quantize -> RT_X_Q8 (32 blocks)
mov rcx, [r13 + RT_X_NORM]
mov rdx, [r13 + RT_X]
mov r8, [rbx + LYR_INPUT_NORM]
add r8, r12
mov r9d, 1024
call rmsnorm_avx2
mov rcx, [r13 + RT_X_NORM]
mov rdx, [r13 + RT_X_Q8]
mov r8d, 32
call quantize_row_q8_0_avx2
; Branch on full_attn_mask (0x00888888: layers 3, 7, 11, 15, 19, 23)
mov eax, [r12 + HDR_FULL_ATTN_MASK]
bt eax, r14d
jc .full_gqa_layer
; =========================================================================
; Path A: Gated DeltaNet Layer (18 of 24 layers)
; =========================================================================
; Project Q, K, V, Z (8192 x 1024) and beta, alpha (32 x 1024)
mov rcx, [r13 + RT_QKVZ]
mov rdx, [rbx + LYR_DN_IN_QKVZ_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 8192
mov qword [rsp + 0x20], 32
call mp_matvec_q8_0
mov rcx, [r13 + RT_BA]
mov rdx, [rbx + LYR_DN_IN_BA_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 32
mov qword [rsp + 0x20], 32
call mp_matvec_q8_0
; Causal conv1d (k=4) + SiLU + L2-norm(Q,K) + compute g[16], beta[16]
mov rcx, r12 ; asmbin_base
mov rdx, r13 ; RuntimeState*
mov r8, rbx ; LayerDesc*
mov r9, rsi ; dn_layer_idx (0..17)
call deltanet_conv_and_gates
; Parallel 16-head fused L1-resident DeltaNet recurrence
; Layer state offset = dn_layer_idx * 1 MiB (rsi << 20)
mov rcx, rsi
shl rcx, 20
add rcx, [r13 + RT_DN_STATES] ; S_layer (16 * 64 KiB)
mov rdx, [r13 + RT_QKVZ] ; q (offset 0)
lea r8, [rdx + 2048 * 4] ; k (offset 8 KiB)
lea r9, [rdx + 4096 * 4] ; v (offset 16 KiB)
mov rax, [r13 + RT_MIX_O]
mov [rsp + 0x20], rax ; o (2048 floats)
mov rax, [r13 + RT_G_DECAY]
mov [rsp + 0x28], rax ; g[16]
mov rax, [r13 + RT_BETA_GATE]
mov [rsp + 0x30], rax ; beta[16]
call mp_deltanet_heads
; Per-head gated RMSNorm: o = rmsnorm(o, norm_w) * SiLU(z)
mov rcx, [r13 + RT_MIX_O]
mov rdx, [r13 + RT_QKVZ]
add rdx, 6144 * 4 ; z (offset 24 KiB)
mov r8, [rbx + LYR_DN_NORM_W]
add r8, r12
call deltanet_gated_norm
; Quantize o[2048] (64 blocks) & project out_proj (1024 x 2048)
mov rcx, [r13 + RT_MIX_O]
mov rdx, [r13 + RT_X_Q8]
mov r8d, 64
call quantize_row_q8_0_avx2
mov rcx, [r13 + RT_ATTN_OUT]
mov rdx, [rbx + LYR_DN_OUT_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 1024
mov qword [rsp + 0x20], 64
call mp_matvec_q8_0
inc rsi ; dn_layer_idx++
jmp .post_mixer
; =========================================================================
; Path B: Full GQA + Output Gate Layer (6 of 24 layers)
; =========================================================================
.full_gqa_layer:
; Reuse RT_QKVZ buffer for Q+gate (4096), K (512), V (512)
mov rcx, [r13 + RT_QKVZ]
mov rdx, [rbx + LYR_GQA_Q_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 4096 ; 8 heads * 256 Q + 8 heads * 256 gate
mov qword [rsp + 0x20], 32
call mp_matvec_q8_0
mov rcx, [r13 + RT_QKVZ]
add rcx, 4096 * 4
mov rdx, [rbx + LYR_GQA_K_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 512 ; 2 KV heads * 256
mov qword [rsp + 0x20], 32
call mp_matvec_q8_0
mov rcx, [r13 + RT_QKVZ]
add rcx, 4608 * 4
mov rdx, [rbx + LYR_GQA_V_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 512
mov qword [rsp + 0x20], 32
call mp_matvec_q8_0
; Q/K RMSNorm + partial RoPE(64) + KV cache update + 8-head GQA + sigmoid gate
mov rcx, r12 ; asmbin_base
mov rdx, r13 ; RuntimeState*
mov r8, rbx ; LayerDesc*
mov r9, rdi ; gqa_layer_idx (0..5)
mov [rsp + 0x20], ebp ; pos
call gqa_attention_step
; Quantize o[2048] (64 blocks) & project o_proj (1024 x 2048)
mov rcx, [r13 + RT_MIX_O]
mov rdx, [r13 + RT_X_Q8]
mov r8d, 64
call quantize_row_q8_0_avx2
mov rcx, [r13 + RT_ATTN_OUT]
mov rdx, [rbx + LYR_GQA_O_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 1024
mov qword [rsp + 0x20], 64
call mp_matvec_q8_0
inc rdi ; gqa_layer_idx++
; =========================================================================
; Shared Residual + SwiGLU FFN (3584 intermediate)
; =========================================================================
.post_mixer:
mov rcx, [r13 + RT_X]
mov rdx, [r13 + RT_ATTN_OUT]
mov r8d, 1024
call vec_add_avx2 ; x += attn_out
mov rcx, [r13 + RT_X_NORM]
mov rdx, [r13 + RT_X]
mov r8, [rbx + LYR_POST_ATTN_NORM]
add r8, r12
mov r9d, 1024
call rmsnorm_avx2
mov rcx, [r13 + RT_X_NORM]
mov rdx, [r13 + RT_X_Q8]
mov r8d, 32
call quantize_row_q8_0_avx2
mov rcx, [r13 + RT_MLP_GATE]
mov rdx, [rbx + LYR_MLP_GATE_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 3584
mov qword [rsp + 0x20], 32
call mp_matvec_q8_0
mov rcx, [r13 + RT_MLP_UP]
mov rdx, [rbx + LYR_MLP_UP_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 3584
mov qword [rsp + 0x20], 32
call mp_matvec_q8_0
mov rcx, [r13 + RT_MLP_GATE] ; gate = SiLU(gate) * up
mov rdx, [r13 + RT_MLP_UP]
mov r8d, 3584
call swiglu_avx2
mov rcx, [r13 + RT_MLP_GATE]
mov rdx, [r13 + RT_X_Q8]
mov r8d, 112 ; 3584 / 32 blocks
call quantize_row_q8_0_avx2
mov rcx, [r13 + RT_ATTN_OUT]
mov rdx, [rbx + LYR_MLP_DOWN_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, 1024
mov qword [rsp + 0x20], 112
call mp_matvec_q8_0
mov rcx, [r13 + RT_X]
mov rdx, [r13 + RT_ATTN_OUT]
mov r8d, 1024
call vec_add_avx2 ; x += ffn_out
inc r14d
cmp r14d, [r12 + HDR_NUM_LAYERS]
jb .layer_loop
; --- 3. Final RMSNorm -> Tied LM Head (248,320 x 1,024) -> Argmax --------
cmp qword [r13 + RT_NEED_LOGITS], 0
je .no_logits
mov rcx, [r13 + RT_X_NORM]
mov rdx, [r13 + RT_X]
mov r8, [r12 + HDR_OFF_FINAL_NORM]
add r8, r12
mov r9d, 1024
call rmsnorm_avx2
mov rcx, [r13 + RT_X_NORM]
mov rdx, [r13 + RT_X_Q8]
mov r8d, 32
call quantize_row_q8_0_avx2
mov rcx, [r13 + RT_LOGITS]
mov rdx, [r12 + HDR_OFF_EMBED_Q8]
add rdx, r12
mov r8, [r13 + RT_X_Q8]
mov r9d, [r12 + HDR_VOCAB_SIZE] ; 248,320 rows sharded across all cores
mov qword [rsp + 0x20], 32
call mp_matvec_q8_0
mov rcx, [r13 + RT_LOGITS]
mov edx, [r12 + HDR_VOCAB_SIZE]
call argmax_f32_avx2 ; Returns EAX = next_token_id
jmp .fwd_ret
.no_logits:
xor eax, eax
.fwd_ret:
add rsp, 0x48
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
