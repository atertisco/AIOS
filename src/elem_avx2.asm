; =============================================================================
; elem_avx2.asm — Pure NASM AVX2 Elementwise & Utility Kernels for Qwen 3.5
; Requires: BITS 64, DEFAULT REL, Microsoft x64 ABI (AVX2 + FMA + F16C)
; =============================================================================
; -----------------------------------------------------------------------------
; 1. vec_add_avx2: a[i] += b[i]
; IN: RCX = float *a, RDX = const float *b, R8D = uint32_t n (multiple of 8)
; -----------------------------------------------------------------------------
vec_add_avx2:
mov r8d, r8d ; Zero-extend n
test r8, r8
jz .done
xor eax, eax
.loop:
vmovups ymm0, [rcx + rax*4]
vaddps ymm0, ymm0, [rdx + rax*4]
vmovups [rcx + rax*4], ymm0
add rax, 8
cmp rax, r8
jb .loop
vzeroupper
.done:
ret
; -----------------------------------------------------------------------------
; 2. dequant_row_q8_0_avx2: Unpack Q8_0 blocks -> FP32 (used for embedding row)
; IN: RCX = const Q8_0Block *src (34 B/blk)
; RDX = float *dst (128 B/blk)
; R8D = uint32_t n_blocks (K / 32)
; -----------------------------------------------------------------------------
dequant_row_q8_0_avx2:
test r8d, r8d
jz .done
.blk_loop:
; Broadcast block FP16 scale -> ymm4
movzx eax, word [rcx]
vmovd xmm4, eax
vcvtph2ps xmm4, xmm4
vbroadcastss ymm4, xmm4
; Sign-extend 4 x 8 int8 weights -> int32 -> fp32 -> scale -> store
vpmovsxbd ymm0, qword [rcx + 2]
vpmovsxbd ymm1, qword [rcx + 10]
vpmovsxbd ymm2, qword [rcx + 18]
vpmovsxbd ymm3, qword [rcx + 26]
vcvtdq2ps ymm0, ymm0
vcvtdq2ps ymm1, ymm1
vcvtdq2ps ymm2, ymm2
vcvtdq2ps ymm3, ymm3
vmulps ymm0, ymm0, ymm4
vmulps ymm1, ymm1, ymm4
vmulps ymm2, ymm2, ymm4
vmulps ymm3, ymm3, ymm4
vmovups [rdx + 0], ymm0
vmovups [rdx + 32], ymm1
vmovups [rdx + 64], ymm2
vmovups [rdx + 96], ymm3
add rcx, 34
add rdx, 128
dec r8d
jnz .blk_loop
vzeroupper
.done:
ret
; -----------------------------------------------------------------------------
; 3. rmsnorm_avx2: out[i] = x[i] * (1 / sqrt(mean(x^2) + 1e-6)) * w[i]
; IN: RCX = float *out, RDX = const float *x, R8 = const float *w
; R9D = uint32_t n (multiple of 8)
; -----------------------------------------------------------------------------
rmsnorm_avx2:
mov r9d, r9d ; Zero-extend n
test r9, r9
jz .done
; Pass 1: Accumulate sum(x[i]^2)
vxorps ymm0, ymm0, ymm0
xor eax, eax
.sum_loop:
vmovups ymm1, [rdx + rax*4]
vfmadd231ps ymm0, ymm1, ymm1
add rax, 8
cmp rax, r9
jb .sum_loop
; Horizontal sum of ymm0 -> xmm0[0]
vextractf128 xmm1, ymm0, 1
vaddps xmm0, xmm0, xmm1
vhaddps xmm0, xmm0, xmm0
vhaddps xmm0, xmm0, xmm0
; inv_rms = 1.0f / sqrtf(sum_sq / n + 1e-6f)
vcvtsi2ss xmm1, xmm1, r9d
vdivss xmm0, xmm0, xmm1
vaddss xmm0, xmm0, [const_rms_eps]
vsqrtss xmm0, xmm0, xmm0
vmovss xmm1, [const_one_scalar]
vdivss xmm0, xmm1, xmm0
vbroadcastss ymm2, xmm0 ; ymm2 = inv_rms
; Pass 2: out[i] = (x[i] * inv_rms) * w[i]
xor eax, eax
.norm_loop:
vmovups ymm0, [rdx + rax*4]
vmulps ymm0, ymm0, ymm2
vmulps ymm0, ymm0, [r8 + rax*4]
vmovups [rcx + rax*4], ymm0
add rax, 8
cmp rax, r9
jb .norm_loop
vzeroupper
.done:
ret
; -----------------------------------------------------------------------------
; 4. swiglu_avx2: gate[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
; IN: RCX = float *gate (in-place), RDX = const float *up
; R8D = uint32_t n (multiple of 8)
; -----------------------------------------------------------------------------
swiglu_avx2:
mov r8d, r8d ; Zero-extend n
test r8, r8
jz .done
xor eax, eax
.loop:
vmovups ymm0, [rcx + rax*4] ; ymm0 = x
; --- Fast AVX2 expf(z) where z = -x ---
vxorps ymm1, ymm0, [const_sign_vec]; ymm1 = -x
vmaxps ymm1, ymm1, [const_exp_lo] ; Clamp [-87.336544, 88.376262]
vminps ymm1, ymm1, [const_exp_hi]
; Cody-Waite range reduction: k = round(z * log2(e)), r = z - k*ln2_hi - k*ln2_lo
vmulps ymm2, ymm1, [const_log2e_vec]
vroundps ymm2, ymm2, 0 ; ymm2 = k (float, round-to-nearest-even)
vfnmadd231ps ymm1, ymm2, [const_ln2_hi]
vfnmadd231ps ymm1, ymm2, [const_ln2_lo] ; ymm1 = r in [-ln2/2, +ln2/2]
; Degree-5 Horner polynomial for exp(r)
vmovaps ymm3, [const_exp_c5]
vfmadd213ps ymm3, ymm1, [const_exp_c4]
vfmadd213ps ymm3, ymm1, [const_exp_c3]
vfmadd213ps ymm3, ymm1, [const_exp_c2]
vfmadd213ps ymm3, ymm1, [const_one_vec]
vfmadd213ps ymm3, ymm1, [const_one_vec]
; Reconstruct 2^k via IEEE 754 exponent bits: (int32(k) + 127) << 23
vcvtps2dq ymm2, ymm2
vpaddd ymm2, ymm2, [const_127_vec]
vpslld ymm2, ymm2, 23
vmulps ymm3, ymm3, ymm2 ; ymm3 = exp(-x)
; SiLU(x) * up = (x / (1 + exp(-x))) * up
vaddps ymm3, ymm3, [const_one_vec]
vdivps ymm0, ymm0, ymm3
vmulps ymm0, ymm0, [rdx + rax*4]
vmovups [rcx + rax*4], ymm0
add rax, 8
cmp rax, r8
jb .loop
vzeroupper
.done:
ret
; -----------------------------------------------------------------------------
; 5. argmax_f32_avx2: Return index of maximum float in x[0..n-1]
; IN: RCX = const float *x, EDX = uint32_t n
; OUT: EAX = argmax index (0 if n == 0)
; -----------------------------------------------------------------------------
argmax_f32_avx2:
mov edx, edx ; Zero-extend n
test rdx, rdx
jz .empty
sub rsp, 64 ; Spill space for 8-lane reduction
vbroadcastss ymm0, [const_neg_inf] ; ymm0 = best_val[8]
vpxor ymm1, ymm1, ymm1 ; ymm1 = best_idx[8]
vmovaps ymm2, [const_idx_0_7] ; ymm2 = cur_idx[8]
vmovaps ymm3, [const_idx_step8] ; ymm3 = {8,8,8,8,8,8,8,8}
xor r8, r8 ; r8 = i
mov r9, rdx
and r9, ~7 ; r9 = n & ~7 (vectorized bound)
cmp r8, r9
jae .reduce
.vec_loop:
vmovups ymm4, [rcx + r8*4]
vcmpps ymm5, ymm4, ymm0, 14 ; _CMP_GT_OQ: val > best_val
vblendvps ymm0, ymm0, ymm4, ymm5 ; Update winning values
vblendvps ymm1, ymm1, ymm2, ymm5 ; Update winning indices
vpaddd ymm2, ymm2, ymm3 ; cur_idx += 8
add r8, 8
cmp r8, r9
jb .vec_loop
.reduce:
vmovups [rsp], ymm0 ; Spill 8 lane max values
vmovups [rsp + 32], ymm1 ; Spill 8 lane max indices
vzeroupper
; Scalar horizontal reduction across the 8 spilled lanes
vmovss xmm0, [const_neg_inf]
xor eax, eax
xor r10d, r10d
.lane_loop:
vmovss xmm1, [rsp + r10*4]
vucomiss xmm1, xmm0
ja .take_lane
jne .next_lane ; lower value: skip
mov r11d, [rsp + 32 + r10*4] ; equal value: keep the smaller index
cmp r11d, eax
jae .next_lane
mov eax, r11d
jmp .next_lane
.take_lane:
vmovss xmm0, xmm1
mov eax, [rsp + 32 + r10*4]
.next_lane:
inc r10d
cmp r10d, 8
jb .lane_loop
; Handle any scalar tail elements (if n % 8 != 0)
.tail_loop:
cmp r8, rdx
jae .done
vmovss xmm1, [rcx + r8*4]
vucomiss xmm1, xmm0
jbe .next_tail
vmovss xmm0, xmm1
mov eax, r8d
.next_tail:
inc r8
jmp .tail_loop
.done:
add rsp, 64
ret
.empty:
xor eax, eax
ret
; =============================================================================
; Constants (place in .data section; 32-byte aligned)
; =============================================================================
align 32
const_sign_vec: times 8 dd 0x80000000
const_exp_lo: times 8 dd -87.336544
const_exp_hi: times 8 dd 88.376262
const_log2e_vec: times 8 dd 1.44269504
const_ln2_hi: times 8 dd 0.693359375
const_ln2_lo: times 8 dd -2.12194440e-4
const_exp_c5: times 8 dd 0.00833333377
const_exp_c4: times 8 dd 0.0416666679
const_exp_c3: times 8 dd 0.166666672
const_exp_c2: times 8 dd 0.5
const_one_vec: times 8 dd 1.0
const_127_vec: times 8 dd 127
const_idx_0_7: dd 0, 1, 2, 3, 4, 5, 6, 7
const_idx_step8: times 8 dd 8
const_rms_eps: dd 1.0e-6
const_one_scalar: dd 1.0
const_neg_inf: dd 0xFF800000
