; =============================================================================
; kernels_avx2.asm — AVX2 + FMA + F16C Kernels for Qwen 3.5 0.8B
; Requires: BITS 64, DEFAULT REL, Microsoft x64 ABI
; =============================================================================
; -----------------------------------------------------------------------------
; 1. quantize_row_q8_0_avx2: Quantize FP32 activation vector -> Q8_0 blocks
; IN: RCX = const float *x (n_blocks * 32 floats)
; RDX = Q8_0Block *out (n_blocks * 34 bytes)
; R8 = uint64_t n_blocks (K / 32)
; -----------------------------------------------------------------------------
quantize_row_q8_0_avx2:
test r8, r8
jz .done
vbroadcastss ymm5, dword [const_abs_mask]
.blk_loop:
; Find max(|x[0..31]|) across 4 AVX2 registers
vandps ymm0, ymm5, [rcx + 0]
vandps ymm1, ymm5, [rcx + 32]
vandps ymm2, ymm5, [rcx + 64]
vandps ymm3, ymm5, [rcx + 96]
vmaxps ymm0, ymm0, ymm1
vmaxps ymm2, ymm2, ymm3
vmaxps ymm0, ymm0, ymm2
vextractf128 xmm1, ymm0, 1
vmaxps xmm0, xmm0, xmm1
vpermilps xmm1, xmm0, 0x4E ; Swap 64-bit halves
vmaxps xmm0, xmm0, xmm1
vpermilps xmm1, xmm0, 0xB1 ; Swap adjacent 32-bit floats
vmaxps xmm0, xmm0, xmm1 ; xmm0[0] = max_abs
; scale = max_abs / 127.0f -> store IEEE FP16 at block header [rdx]
vmulss xmm1, xmm0, [const_inv_127]
vcvtps2ph xmm2, xmm1, 0 ; Round-to-nearest-even -> FP16
vmovd eax, xmm2
mov [rdx], ax
; Compute inv_scale from the exact rounded FP16 scale (0 if block is zero)
vcvtph2ps xmm1, xmm2
vxorps xmm2, xmm2, xmm2
vucomiss xmm1, xmm2
je .zero_scale
vmovss xmm2, [const_one_f32]
vdivss xmm2, xmm2, xmm1
.zero_scale:
vbroadcastss ymm4, xmm2 ; ymm4 = inv_scale
; Scale & round 32 floats -> int32 -> pack to sequential int8[32]
vmulps ymm0, ymm4, [rcx + 0]
vcvtps2dq ymm0, ymm0
vmulps ymm1, ymm4, [rcx + 32]
vcvtps2dq ymm1, ymm1
vmulps ymm2, ymm4, [rcx + 64]
vcvtps2dq ymm2, ymm2
vmulps ymm3, ymm4, [rcx + 96]
vcvtps2dq ymm3, ymm3
vpackssdw ymm0, ymm0, ymm1 ; Pack int32 -> int16 (in-lane)
vpermq ymm0, ymm0, 0xD8 ; Restore sequential 0..15 order
vpackssdw ymm2, ymm2, ymm3
vpermq ymm2, ymm2, 0xD8 ; Restore sequential 16..31 order
vpacksswb ymm0, ymm0, ymm2 ; Pack int16 -> int8 (in-lane)
vpermq ymm0, ymm0, 0xD8 ; Restore sequential 0..31 order
vpmaxsb ymm0, ymm0, [const_neg127] ; Clamp [-127, 127] (prevents vpmaddubsw overflow)
vmovdqu [rdx + 2], ymm0
add rcx, 128
add rdx, 34
dec r8
jnz .blk_loop
vzeroupper
.done:
ret
; -----------------------------------------------------------------------------
; 2. matvec_q8_0_avx2: y[row] = dot(W[row], x_q8) for a shard of rows
; IN: RCX = const Q8_0Block *W_shard (rows * n_blocks * 34 bytes)
; RDX = const Q8_0Block *x_q8 (n_blocks * 34 bytes)
; R8 = float *y_out (rows floats)
; R9 = uint64_t rows (rows assigned to this core)
; [rsp+0x28] = uint64_t n_blocks (K / 32)
; -----------------------------------------------------------------------------
matvec_q8_0_avx2:
mov r10, [rsp + 0x28] ; r10 = n_blocks (5th arg)
test r9, r9
jz .done
test r10, r10
jz .done
push rbx
vpbroadcastw ymm1, word [const_one_i16]
.row_loop:
vxorps ymm0, ymm0, ymm0 ; ymm0 = FP32 row accumulator (8 lanes)
mov r11, rdx ; r11 = x_ptr (reset each row)
mov rbx, r10 ; rbx = block counter
.blk_loop:
; Signed INT8 x INT8 -> INT32 partial sums without AVX-512 VNNI:
; |w| * (x * sign(w)) == w * x
vmovdqu ymm2, [rcx + 2] ; ymm2 = w_qs[0..31]
vmovdqu ymm3, [r11 + 2] ; ymm3 = x_qs[0..31]
vpsignb ymm3, ymm3, ymm2 ; ymm3 = x * sign(w) (signed int8)
vpabsb ymm2, ymm2 ; ymm2 = |w| (unsigned 0..127)
vpmaddubsw ymm2, ymm2, ymm3 ; 16 x int16 (max 2*127*127 = 32258, no saturation)
vpmaddwd ymm2, ymm2, ymm1 ; 8 x int32
vcvtdq2ps ymm2, ymm2 ; 8 x fp32
; Load & multiply block FP16 scales (d_w * d_x) via F16C
movzx eax, word [rcx]
vmovd xmm4, eax
vcvtph2ps xmm4, xmm4 ; d_w
movzx eax, word [r11]
vmovd xmm5, eax
vcvtph2ps xmm5, xmm5 ; d_x
vmulss xmm4, xmm4, xmm5
vbroadcastss ymm4, xmm4
vfmadd231ps ymm0, ymm2, ymm4 ; acc += partial_dots * (d_w * d_x)
add rcx, 34
add r11, 34
dec rbx
jnz .blk_loop
; Horizontal sum of ymm0 -> scalar float
vextractf128 xmm2, ymm0, 1
vaddps xmm0, xmm0, xmm2
vhaddps xmm0, xmm0, xmm0
vhaddps xmm0, xmm0, xmm0
vmovss [r8], xmm0
add r8, 4
dec r9
jnz .row_loop
vzeroupper
pop rbx
.done:
ret
; -----------------------------------------------------------------------------
; 3. deltanet_step_head_avx2: Fused L1-resident Gated DeltaNet step (D = 128)
; S_t = g * S_{t-1} + k (x) beta * (v - g * S_{t-1}^T * k)
; o_t = q^T * S_t
; IN: RCX = float *S (128x128 row-major, 32-byte aligned, in-place)
; RDX = const float *q (128 floats)
; R8 = const float *k (128 floats)
; R9 = const float *v (128 floats)
; [rsp+0x28] = float *o (128 floats, output)
; [rsp+0x30] = float g (scalar decay = exp(g_t))
; [rsp+0x38] = float beta (scalar gate = sigmoid(beta_t))
; -----------------------------------------------------------------------------
deltanet_step_head_avx2:
push rbx
push rsi
push rdi
sub rsp, 144 ; 16-byte aligned; save XMM6..XMM14 (MS x64 ABI)
vmovaps [rsp + 0x00], xmm6
vmovaps [rsp + 0x10], xmm7
vmovaps [rsp + 0x20], xmm8
vmovaps [rsp + 0x30], xmm9
vmovaps [rsp + 0x40], xmm10
vmovaps [rsp + 0x50], xmm11
vmovaps [rsp + 0x60], xmm12
vmovaps [rsp + 0x70], xmm13
vmovaps [rsp + 0x80], xmm14
; Stack args shifted by 24 (3 pushes) + 144 = 0xA8:
; o = [rsp + 0xD0], g = [rsp + 0xD8], beta = [rsp + 0xE0]
mov r10, [rsp + 0xD0] ; r10 = o_ptr
xor ebx, ebx ; rbx = col_byte_off (0, 128, 256, 384)
.col_strip_loop:
; --- Pass A: Decay S_strip *= g, accumulate r_strip = S_decayed^T * k ----
; Working set = 128 rows * 32 floats * 4 B = 16 KiB (fits inside L1D cache)
vbroadcastss ymm12, dword [rsp + 0xD8] ; ymm12 = g
vxorps ymm0, ymm0, ymm0 ; ymm0..ymm3 = r[j0..j0+31]
vxorps ymm1, ymm1, ymm1
vxorps ymm2, ymm2, ymm2
vxorps ymm3, ymm3, ymm3
lea rsi, [rcx + rbx] ; rsi = &S[0, j0]
xor edi, edi ; edi = row byte offset (0..508)
.pass_a:
vbroadcastss ymm13, dword [r8 + rdi] ; ymm13 = k[i]
vmulps ymm4, ymm12, [rsi + 0]
vmulps ymm5, ymm12, [rsi + 32]
vmulps ymm6, ymm12, [rsi + 64]
vmulps ymm7, ymm12, [rsi + 96]
vmovaps [rsi + 0], ymm4
vmovaps [rsi + 32], ymm5
vmovaps [rsi + 64], ymm6
vmovaps [rsi + 96], ymm7
vfmadd231ps ymm0, ymm13, ymm4 ; r += k[i] * (g * S[i, j0..j0+31])
vfmadd231ps ymm1, ymm13, ymm5
vfmadd231ps ymm2, ymm13, ymm6
vfmadd231ps ymm3, ymm13, ymm7
add rsi, 512 ; Next row (128 floats)
add edi, 4
cmp edi, 512
jb .pass_a
; --- Compute delta_strip = beta * (v_strip - r_strip) in ymm0..ymm3 ------
vbroadcastss ymm14, dword [rsp + 0xE0] ; ymm14 = beta
vmovups ymm4, [r9 + rbx + 0]
vmovups ymm5, [r9 + rbx + 32]
vmovups ymm6, [r9 + rbx + 64]
vmovups ymm7, [r9 + rbx + 96]
vsubps ymm0, ymm4, ymm0
vsubps ymm1, ymm5, ymm1
vsubps ymm2, ymm6, ymm2
vsubps ymm3, ymm7, ymm3
vmulps ymm0, ymm0, ymm14 ; ymm0..ymm3 = delta[j0..j0+31]
vmulps ymm1, ymm1, ymm14
vmulps ymm2, ymm2, ymm14
vmulps ymm3, ymm3, ymm14
; --- Pass B (100% L1 Hit): S_strip += k[i]*delta, o_strip += q[i]*S ------
vxorps ymm4, ymm4, ymm4 ; ymm4..ymm7 = o[j0..j0+31]
vxorps ymm5, ymm5, ymm5
vxorps ymm6, ymm6, ymm6
vxorps ymm7, ymm7, ymm7
lea rsi, [rcx + rbx]
xor edi, edi
.pass_b:
vbroadcastss ymm13, dword [r8 + rdi] ; ymm13 = k[i]
vbroadcastss ymm12, dword [rdx + rdi] ; ymm12 = q[i]
vmovaps ymm8, [rsi + 0]
vmovaps ymm9, [rsi + 32]
vmovaps ymm10, [rsi + 64]
vmovaps ymm11, [rsi + 96]
vfmadd231ps ymm8, ymm13, ymm0 ; S_new = S_decayed + k[i] * delta
vfmadd231ps ymm9, ymm13, ymm1
vfmadd231ps ymm10, ymm13, ymm2
vfmadd231ps ymm11, ymm13, ymm3
vmovaps [rsi + 0], ymm8
vmovaps [rsi + 32], ymm9
vmovaps [rsi + 64], ymm10
vmovaps [rsi + 96], ymm11
vfmadd231ps ymm4, ymm12, ymm8 ; o += q[i] * S_new
vfmadd231ps ymm5, ymm12, ymm9
vfmadd231ps ymm6, ymm12, ymm10
vfmadd231ps ymm7, ymm12, ymm11
add rsi, 512
add edi, 4
cmp edi, 512
jb .pass_b
; Store output strip o[j0..j0+31]
vmovups [r10 + rbx + 0], ymm4
vmovups [r10 + rbx + 32], ymm5
vmovups [r10 + rbx + 64], ymm6
vmovups [r10 + rbx + 96], ymm7
add rbx, 128 ; Next 32-float strip
cmp rbx, 512
jb .col_strip_loop
vmovaps xmm6, [rsp + 0x00]
vmovaps xmm7, [rsp + 0x10]
vmovaps xmm8, [rsp + 0x20]
vmovaps xmm9, [rsp + 0x30]
vmovaps xmm10, [rsp + 0x40]
vmovaps xmm11, [rsp + 0x50]
vmovaps xmm12, [rsp + 0x60]
vmovaps xmm13, [rsp + 0x70]
vmovaps xmm14, [rsp + 0x80]
vzeroupper
add rsp, 144
pop rdi
pop rsi
pop rbx
ret
; =============================================================================
; Read-only constants (place in .data section; 32-byte aligned)
; =============================================================================
align 32
const_neg127: times 32 db -127
const_abs_mask: dd 0x7FFFFFFF
const_inv_127: dd 0.00787401575 ; 1.0f / 127.0f
const_one_f32: dd 1.0
const_one_i16: dw 1
