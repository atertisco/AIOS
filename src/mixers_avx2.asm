; =============================================================================
; mixers_avx2.asm — DeltaNet Conv/Gates, Gated Norm, and Partial-RoPE GQA
; Requires: asmbin_fmt.inc, elem_avx2.asm (rmsnorm_avx2 & const_* vectors)
; BITS 64, DEFAULT REL, Microsoft x64 ABI (AVX2 + FMA)
; =============================================================================
%define DN_CONV_CHANNELS 6144 ; Q(2048) + K(2048) + V(2048)
%define DN_CONV_FRAME_B 24576 ; 6144 * 4 bytes
%define DN_CONV_LAYER_B 73728 ; 3 previous frames * 24576 bytes
%define GQA_MAX_SEQ 8192 ; Static KV capacity (192 MiB for 6 layers, FP32)
%define GQA_KV_FRAME_B 2048 ; 2 KV heads * 256 floats * 4 bytes
%define GQA_KV_HALF_B (GQA_MAX_SEQ * GQA_KV_FRAME_B) ; 16 MiB per K or V
%define GQA_KV_LAYER_B (GQA_KV_HALF_B * 2) ; 32 MiB per layer
; -----------------------------------------------------------------------------
; Internal Helper: exp_ymm0_avx2 (ymm0 = expf(ymm0); clobbers ymm1..ymm3 only)
; -----------------------------------------------------------------------------
exp_ymm0_avx2:
vmaxps ymm0, ymm0, [const_exp_lo]
vminps ymm0, ymm0, [const_exp_hi]
vmulps ymm2, ymm0, [const_log2e_vec]
vroundps ymm2, ymm2, 0
vfnmadd231ps ymm0, ymm2, [const_ln2_hi]
vfnmadd231ps ymm0, ymm2, [const_ln2_lo]
vmovaps ymm3, [const_exp_c5]
vfmadd213ps ymm3, ymm0, [const_exp_c4]
vfmadd213ps ymm3, ymm0, [const_exp_c3]
vfmadd213ps ymm3, ymm0, [const_exp_c2]
vfmadd213ps ymm3, ymm0, [const_one_vec]
vfmadd213ps ymm3, ymm0, [const_one_vec]
vcvtps2dq ymm2, ymm2
vpaddd ymm2, ymm2, [const_127_vec]
vpslld ymm2, ymm2, 23
vmulps ymm0, ymm3, ymm2
ret
; -----------------------------------------------------------------------------
; Internal Helper: log_ymm0_avx2 (ymm0 = logf(ymm0) for x > 0; clobbers ymm1..3)
; -----------------------------------------------------------------------------
log_ymm0_avx2:
; Split x = 2^e * m with m in [sqrt(0.5), sqrt(2)]
vpsubd ymm1, ymm0, [const_log_sqrt05]
vpsrad ymm1, ymm1, 23 ; ymm1 = int32 e
vpslld ymm2, ymm1, 23
vpsubd ymm0, ymm0, ymm2 ; ymm0 = m
vsubps ymm0, ymm0, [const_one_vec]; ymm0 = f = m - 1.0
; Degree-5 Horner polynomial for ln(1 + f)
vmovaps ymm3, [const_log_c5]
vfmadd213ps ymm3, ymm0, [const_log_c4]
vfmadd213ps ymm3, ymm0, [const_log_c3]
vfmadd213ps ymm3, ymm0, [const_log_c2]
vfmadd213ps ymm3, ymm0, [const_one_vec]
vmulps ymm3, ymm3, ymm0 ; ymm3 = ln(1 + f)
vcvtdq2ps ymm1, ymm1
vfmadd231ps ymm3, ymm1, [const_ln2_full]
vmovaps ymm0, ymm3
ret
; -----------------------------------------------------------------------------
; 1. deltanet_conv_and_gates:
; - Depthwise causal conv1d (k=4) + SiLU on Q, K, V (6144 channels)
; - Per-head L2-norm on Q (scaled by 1/sqrt(128)) and K (16 heads x 128)
; - Gate calculation: beta[h] = sigmoid(ba[h]),
; g[h] = exp(-exp(A_log[h]) * softplus(ba[16+h] + dt_bias[h]))
; IN: RCX = asmbin_base, RDX = RuntimeState*, R8 = LayerDesc*, R9 = dn_idx
; -----------------------------------------------------------------------------
deltanet_conv_and_gates:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
mov r12, rcx ; R12 = asmbin_base
mov r13, rdx ; R13 = RuntimeState*
mov r14, r8 ; R14 = LayerDesc*
; R15 = &conv_state[dn_idx] (3 frames of 24576 B)
mov rax, r9
imul rax, DN_CONV_LAYER_B
add rax, [r13 + RT_DN_CONV]
mov r15, rax
; RBX = tap-major conv1d weights [4][6144]
mov rbx, [r14 + LYR_DN_CONV1D_W]
add rbx, r12
mov rsi, [r13 + RT_QKVZ] ; RSI = Q(0) | K(8K) | V(16K)
; --- Part A: Causal Conv1D (k=4) + State Shift + SiLU (6144 channels) ----
xor edi, edi ; byte offset 0 .. 24576 step 32
.conv_loop:
vmovups ymm0, [r15 + rdi] ; s0 (t-3)
vmulps ymm0, ymm0, [rbx + rdi] ; s0 * w0
vmovups ymm1, [r15 + rdi + DN_CONV_FRAME_B] ; s1 (t-2)
vmovups [r15 + rdi], ymm1 ; shift s1 -> s0
vfmadd231ps ymm0, ymm1, [rbx + rdi + DN_CONV_FRAME_B]
vmovups ymm2, [r15 + rdi + DN_CONV_FRAME_B*2] ; s2 (t-1)
vmovups [r15 + rdi + DN_CONV_FRAME_B], ymm2 ; shift s2 -> s1
vfmadd231ps ymm0, ymm2, [rbx + rdi + DN_CONV_FRAME_B*2]
vmovups ymm3, [rsi + rdi] ; cur (t)
vmovups [r15 + rdi + DN_CONV_FRAME_B*2], ymm3 ; shift cur -> s2
vfmadd231ps ymm0, ymm3, [rbx + rdi + DN_CONV_FRAME_B*3]
; SiLU(y) = y / (1 + exp(-y)) (ymm4 survives exp_ymm0_avx2)
vmovaps ymm4, ymm0
vxorps ymm0, ymm0, [const_sign_vec]
call exp_ymm0_avx2
vaddps ymm0, ymm0, [const_one_vec]
vdivps ymm0, ymm4, ymm0
vmovups [rsi + rdi], ymm0
add edi, 32
cmp edi, DN_CONV_FRAME_B
jb .conv_loop
; --- Part B: Per-Head L2-Norm on 16 Q heads (scaled) & 16 K heads --------
; Q heads: 0..15 at [rsi + h*512], scale = 1/sqrt(128)
; K heads: 16..31 at [rsi + h*512], scale = 1.0
xor ebx, ebx ; head index 0..31
.l2_head_loop:
mov rdi, rbx
shl rdi, 9 ; h * 512 bytes
add rdi, rsi
vxorps ymm0, ymm0, ymm0
xor ecx, ecx
.l2_sum:
vmovups ymm1, [rdi + rcx]
vfmadd231ps ymm0, ymm1, ymm1
add ecx, 32
cmp ecx, 512
jb .l2_sum
vextractf128 xmm1, ymm0, 1
vaddps xmm0, xmm0, xmm1
vhaddps xmm0, xmm0, xmm0
vhaddps xmm0, xmm0, xmm0
vaddss xmm0, xmm0, [const_rms_eps]
vsqrtss xmm0, xmm0, xmm0
vmovss xmm1, [const_inv_sqrt128] ; Q scale = 1/sqrt(128)
cmp ebx, 16
jb .l2_div
vmovss xmm1, [const_one_scalar] ; K scale = 1.0
.l2_div:
vdivss xmm0, xmm1, xmm0
vbroadcastss ymm2, xmm0
xor ecx, ecx
.l2_scale:
vmovups ymm0, [rdi + rcx]
vmulps ymm0, ymm0, ymm2
vmovups [rdi + rcx], ymm0
add ecx, 32
cmp ecx, 512
jb .l2_scale
inc ebx
cmp ebx, 32
jb .l2_head_loop
; --- Part C: Compute beta[16] and decay g[16] (2 x 8-wide AVX2 passes) ---
mov rsi, [r13 + RT_BA] ; beta_raw[0..15], alpha_raw[16..31]
mov rdi, [r13 + RT_BETA_GATE]
mov rbp, [r13 + RT_G_DECAY]
mov r8, [r14 + LYR_DN_A_LOG]
add r8, r12
mov r9, [r14 + LYR_DN_DT_BIAS]
add r9, r12
xor ebx, ebx ; byte offset 0, 32 (8 heads each)
.gate_loop:
; beta = 1 / (1 + exp(-beta_raw))
vmovups ymm0, [rsi + rbx]
vxorps ymm0, ymm0, [const_sign_vec]
call exp_ymm0_avx2
vaddps ymm0, ymm0, [const_one_vec]
vmovaps ymm1, [const_one_vec]
vdivps ymm0, ymm1, ymm0
vmovups [rdi + rbx], ymm0
; u = alpha_raw + dt_bias; softplus(u) = (u > 20) ? u : ln(1 + exp(u))
vmovups ymm4, [rsi + rbx + 64] ; alpha_raw[0..7] or [8..15]
vaddps ymm4, ymm4, [r9 + rbx] ; ymm4 = u
vminps ymm0, ymm4, [const_sp_thresh]
call exp_ymm0_avx2
vaddps ymm0, ymm0, [const_one_vec]
call log_ymm0_avx2 ; ymm0 = ln(1 + exp(min(u, 20)))
vcmpps ymm5, ymm4, [const_sp_thresh], 14 ; u > 20.0
vblendvps ymm4, ymm0, ymm4, ymm5 ; ymm4 = softplus(u)
; g = exp(-exp(A_log) * softplus(u))
vmovups ymm0, [r8 + rbx]
call exp_ymm0_avx2 ; ymm0 = exp(A_log)
vmulps ymm0, ymm0, ymm4
vxorps ymm0, ymm0, [const_sign_vec]
call exp_ymm0_avx2 ; ymm0 = g
vmovups [rbp + rbx], ymm0
add ebx, 32
cmp ebx, 64
jb .gate_loop
vzeroupper
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
; -----------------------------------------------------------------------------
; 2. deltanet_gated_norm: Per-head RMSNorm(o_h, w, 128) * SiLU(z_h) (16 heads)
; IN: RCX = float *o (2048), RDX = const float *z (2048), R8 = norm_w (128)
; -----------------------------------------------------------------------------
deltanet_gated_norm:
push rbx
push r12
push r13
push r14
sub rsp, 0x28 ; 16-byte aligned + 32B shadow
mov r12, rcx ; o_ptr
mov r13, rdx ; z_ptr
mov r14, r8 ; norm_w
xor ebx, ebx ; head 0..15
.head_loop:
; In-place RMSNorm on o_h (128 floats)
mov rcx, r12
mov rdx, r12
mov r8, r14
mov r9d, 128
call rmsnorm_avx2
; Multiply o_h[0..127] by SiLU(z_h[0..127])
xor eax, eax
.silu_loop:
vmovups ymm4, [r13 + rax] ; z
vxorps ymm0, ymm4, [const_sign_vec]
call exp_ymm0_avx2
vaddps ymm0, ymm0, [const_one_vec]
vdivps ymm0, ymm4, ymm0 ; SiLU(z)
vmulps ymm0, ymm0, [r12 + rax]
vmovups [r12 + rax], ymm0
add eax, 32
cmp eax, 512
jb .silu_loop
add r12, 512
add r13, 512
inc ebx
cmp ebx, 16
jb .head_loop
vzeroupper
add rsp, 0x28
pop r14
pop r13
pop r12
pop rbx
ret
; -----------------------------------------------------------------------------
; 3. gqa_attention_step: Q/K RMSNorm + Partial RoPE(64) + KV Cache +
; Online-Softmax 8Q/2KV GQA + Output Sigmoid Gate
; IN: RCX = asmbin_base
; RDX = RuntimeState*
; R8 = LayerDesc*
; R9 = gqa_layer_idx (0..5)
; [rsp+0x28] = uint32_t pos
; -----------------------------------------------------------------------------
gqa_attention_step:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 0x168 ; 16B aligned; pos = [rsp + 0x1D0]
mov r12, rcx ; R12 = asmbin_base
mov r13, rdx ; R13 = RuntimeState*
mov r14, r8 ; R14 = LayerDesc*
mov eax, [rsp + 0x1D0]
mov [rsp + 0x130], eax ; cur_pos
; Compute layer K and V cache base pointers
mov rax, r9
imul rax, GQA_KV_LAYER_B
add rax, [r13 + RT_GQA_KV_CACHE]
mov [rsp + 0x120], rax ; layer_k_base
add rax, GQA_KV_HALF_B
mov [rsp + 0x128], rax ; layer_v_base
; --- Step 1: Compute 32 RoPE cos/sin pairs via x87 fsincos ---------------
lea rbx, [const_rope_inv_freq]
xor ecx, ecx
.trig_loop:
fild dword [rsp + 0x130] ; st0 = (double)pos
fmul dword [rbx + rcx*4] ; st0 = pos * inv_freq[d]
fsincos ; st0 = cos, st1 = sin
fstp dword [rsp + 0x20 + rcx*4] ; cos_tbl[d]
fstp dword [rsp + 0xA0 + rcx*4] ; sin_tbl[d]
inc ecx
cmp ecx, 32
jb .trig_loop
; --- Step 2: Q-RMSNorm + Partial RoPE(64) on 8 Q heads -------------------
; RT_QKVZ holds interleaved [Q_h (256), Gate_h (256)] -> stride = 2048 B
mov rsi, [r13 + RT_QKVZ]
mov r15, [r14 + LYR_GQA_Q_NORM]
add r15, r12
xor ebx, ebx
.q_prep:
mov rcx, rsi
mov rdx, rsi
mov r8, r15
mov r9d, 256
call rmsnorm_avx2
; Apply rotate-half partial RoPE on dims [0..31] and [32..63]
xor eax, eax
.q_rope:
vmovups ymm0, [rsi + rax] ; x0
vmovups ymm1, [rsi + rax + 128] ; x1
vmovups ymm2, [rsp + 0x20 + rax] ; cos
vmovups ymm3, [rsp + 0xA0 + rax] ; sin
vmulps ymm4, ymm0, ymm2
vfnmadd231ps ymm4, ymm1, ymm3 ; x0*cos - x1*sin
vmulps ymm5, ymm1, ymm2
vfmadd231ps ymm5, ymm0, ymm3 ; x1*cos + x0*sin
vmovups [rsi + rax], ymm4
vmovups [rsi + rax + 128], ymm5
add eax, 32
cmp eax, 128
jb .q_rope
add rsi, 2048 ; Skip Q_h (1024 B) + Gate_h (1024 B)
inc ebx
cmp ebx, 8
jb .q_prep
; --- Step 3: K-RMSNorm + Partial RoPE(64) on 2 K heads & store KV --------
mov rsi, [r13 + RT_QKVZ]
add rsi, 4096 * 4 ; K[2][256]
mov r15, [r14 + LYR_GQA_K_NORM]
add r15, r12
xor ebx, ebx
.k_prep:
mov rcx, rsi
mov rdx, rsi
mov r8, r15
mov r9d, 256
call rmsnorm_avx2
xor eax, eax
.k_rope:
vmovups ymm0, [rsi + rax]
vmovups ymm1, [rsi + rax + 128]
vmovups ymm2, [rsp + 0x20 + rax]
vmovups ymm3, [rsp + 0xA0 + rax]
vmulps ymm4, ymm0, ymm2
vfnmadd231ps ymm4, ymm1, ymm3
vmulps ymm5, ymm1, ymm2
vfmadd231ps ymm5, ymm0, ymm3
vmovups [rsi + rax], ymm4
vmovups [rsi + rax + 128], ymm5
add eax, 32
cmp eax, 128
jb .k_rope
add rsi, 1024
inc ebx
cmp ebx, 2
jb .k_prep
; Copy K (2048 B) and V (2048 B) into KV cache at slot [pos]
mov eax, [rsp + 0x130]
imul rax, GQA_KV_FRAME_B
mov rdi, [rsp + 0x120]
add rdi, rax ; dst K_cache[pos]
mov rsi, [r13 + RT_QKVZ]
add rsi, 4096 * 4 ; src K
mov rdx, [rsp + 0x128]
add rdx, rax ; dst V_cache[pos]
lea rcx, [rsi + 2048] ; src V
xor eax, eax
.kv_copy:
vmovups ymm0, [rsi + rax]
vmovups [rdi + rax], ymm0
vmovups ymm1, [rcx + rax]
vmovups [rdx + rax], ymm1
add eax, 32
cmp eax, 2048
jb .kv_copy
; --- Step 4: Online-Softmax GQA (8 Q heads -> 2 KV heads) + Sigmoid Gate -
xor r14d, r14d ; h = 0..7
.gqa_head_loop:
; rsi = Q_h, r15 = O_h (accumulator in RT_MIX_O)
mov rax, r14
shl rax, 11 ; h * 2048 B
add rax, [r13 + RT_QKVZ]
mov rsi, rax
mov rax, r14
shl rax, 10 ; h * 1024 B
add rax, [r13 + RT_MIX_O]
mov r15, rax
; Zero O_h[0..255], set m = -inf, l = 0.0
vxorps ymm0, ymm0, ymm0
xor eax, eax
.zero_o:
vmovups [r15 + rax], ymm0
add eax, 32
cmp eax, 1024
jb .zero_o
mov eax, [const_neg_inf]
mov [rsp + 0x134], eax ; m = -inf
mov dword [rsp + 0x138], 0 ; l = 0.0
; kv_head_off = (h >> 2) * 1024 B
mov rbp, r14
shr rbp, 2
shl rbp, 10
xor ebx, ebx ; t = 0..pos
.time_loop:
mov rax, rbx
imul rax, GQA_KV_FRAME_B
add rax, rbp
mov rdi, [rsp + 0x120]
add rdi, rax ; K_cache[t][kv_h]
mov r8, [rsp + 0x128]
add r8, rax ; V_cache[t][kv_h]
; score = dot(Q_h, K_t) * (1 / sqrt(256) = 0.0625)
vxorps ymm0, ymm0, ymm0
xor eax, eax
.dot_loop:
vmovups ymm1, [rsi + rax]
vfmadd231ps ymm0, ymm1, [rdi + rax]
add eax, 32
cmp eax, 1024
jb .dot_loop
vextractf128 xmm1, ymm0, 1
vaddps xmm0, xmm0, xmm1
vhaddps xmm0, xmm0, xmm0
vhaddps xmm0, xmm0, xmm0
vmulss xmm0, xmm0, [const_inv_sqrt256] ; xmm0 = score
; Online softmax update:
; m_new = max(m, score)
; alpha = exp(m - m_new), p = exp(score - m_new)
; l = l * alpha + p
vmovss xmm1, [rsp + 0x134] ; m_old
vmaxss xmm2, xmm1, xmm0 ; m_new
vmovss [rsp + 0x134], xmm2 ; store m_new
vsubss xmm4, xmm1, xmm2 ; lane 0: m_old - m_new
vsubss xmm0, xmm0, xmm2 ; lane 1: score - m_new
vunpcklps xmm0, xmm4, xmm0 ; pack [m_old-m_new, score-m_new]
call exp_ymm0_avx2 ; xmm0 = [alpha, p]
vmovss xmm4, xmm0 ; alpha
vshufps xmm5, xmm0, xmm0, 0x55 ; p
vmovss xmm1, [rsp + 0x138] ; l
vfmadd213ss xmm1, xmm4, xmm5 ; l = l * alpha + p
vmovss [rsp + 0x138], xmm1
vbroadcastss ymm4, xmm4 ; ymm4 = alpha
vbroadcastss ymm5, xmm5 ; ymm5 = p
; O_h = O_h * alpha + p * V_t
xor eax, eax
.v_accum:
vmovups ymm0, [r15 + rax]
vmulps ymm0, ymm0, ymm4
vfmadd231ps ymm0, ymm5, [r8 + rax]
vmovups [r15 + rax], ymm0
add eax, 32
cmp eax, 1024
jb .v_accum
inc ebx
cmp ebx, [rsp + 0x130]
jbe .time_loop
; Finalize O_h = (O_h / l) * sigmoid(Gate_h) (Gate_h is at rsi + 1024)
vmovss xmm0, [const_one_scalar]
vdivss xmm0, xmm0, [rsp + 0x138] ; 1 / l
vbroadcastss ymm4, xmm0
lea rdi, [rsi + 1024] ; Gate_h
xor eax, eax
.gate_out:
vmovups ymm0, [rdi + rax]
vxorps ymm0, ymm0, [const_sign_vec]
call exp_ymm0_avx2
vaddps ymm0, ymm0, [const_one_vec]
vmovaps ymm1, [const_one_vec]
vdivps ymm0, ymm1, ymm0 ; sigmoid(Gate_h)
vmulps ymm0, ymm0, ymm4 ; * (1 / l)
vmulps ymm0, ymm0, [r15 + rax]
vmovups [r15 + rax], ymm0
add eax, 32
cmp eax, 1024
jb .gate_out
inc r14d
cmp r14d, 8
jb .gqa_head_loop
vzeroupper
add rsp, 0x168
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
; =============================================================================
; Additional Constants (place in .data section; 32-byte aligned)
; =============================================================================
align 32
const_log_sqrt05: times 8 dd 0x3F3504F3
const_log_c5: times 8 dd 0.2
const_log_c4: times 8 dd -0.25
const_log_c3: times 8 dd 0.333333343
const_log_c2: times 8 dd -0.5
const_ln2_full: times 8 dd 0.693147181
const_sp_thresh: times 8 dd 20.0
const_inv_sqrt128: dd 0.0883883476 ; 1 / sqrt(128)
const_inv_sqrt256: dd 0.0625 ; 1 / sqrt(256)
; Partial RoPE inverse frequencies: 10,000,000^(-2d / 64) for d = 0..31
align 32
const_rope_inv_freq:
dd 1.00000000e+00, 6.04296390e-01, 3.65174127e-01, 2.20673407e-01
dd 1.33352143e-01, 8.05842188e-02, 4.86967525e-02, 2.94272718e-02
dd 1.77827941e-02, 1.07460783e-02, 6.49381632e-03, 3.92418976e-03
dd 2.37137371e-03, 1.43301257e-03, 8.65964323e-04, 5.23299115e-04
dd 3.16227766e-04, 1.91095297e-04, 1.15478198e-04, 6.97830585e-05
dd 4.21696503e-05, 2.54829675e-05, 1.53992653e-05, 9.30572041e-06
dd 5.62341325e-06, 3.39820833e-06, 2.05352503e-06, 1.24093776e-06
dd 7.49894209e-07, 4.53158364e-07, 2.73841963e-07, 1.65481710e-07
