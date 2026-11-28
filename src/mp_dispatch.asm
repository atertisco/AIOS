; =============================================================================
; mp_dispatch.asm — Persistent EFI_MP_SERVICES_PROTOCOL Worker Pool
; Requires: kernels_avx2.asm (BITS 64, DEFAULT REL, Microsoft x64 ABI)
; =============================================================================
%define BS_CREATE_EVENT 0x50 ; BootServices->CreateEvent
%define MP_GET_NUM_PROCS 0x00 ; MpServices->GetNumberOfProcessors
%define MP_STARTUP_ALL_APS 0x10 ; MpServices->StartupAllAPs
%define JOB_NONE 0
%define JOB_MATVEC 1
%define JOB_DELTANET 2
%define JOB_EXIT 3
; -----------------------------------------------------------------------------
; enable_avx_on_core: Ensure CR4.OSXSAVE + XCR0[x87|SSE|AVX] are active
; (Some UEFI firmwares leave AVX disabled on APs after reset.)
; -----------------------------------------------------------------------------
enable_avx_on_core:
mov rax, cr4
or rax, (1 << 9) | (1 << 18) ; OSFXSR | OSXSAVE
mov cr4, rax
xor ecx, ecx ; XCR0
xgetbv
or eax, 0x07 ; x87 (0) | SSE (1) | AVX (2)
xsetbv
ret
; -----------------------------------------------------------------------------
; mp_init: Locate EFI_MP_SERVICES_PROTOCOL and launch persistent AP workers
; IN: RCX = BootServices*
; OUT: RAX = number of active workers (1 if single-core fallback)
; -----------------------------------------------------------------------------
mp_init:
push rbx
sub rsp, 0x40 ; 16-byte aligned; 32B shadow + 4 stack args
mov rbx, rcx ; rbx = BootServices
call enable_avx_on_core
mov dword [mp_num_workers], 1
; Locate EFI_MP_SERVICES_PROTOCOL
lea rcx, [guid_mp_services]
xor rdx, rdx
lea r8, [mp_proto_ptr]
call [rbx + BS_LOCATE_PROTOCOL]
test rax, rax
jnz .single_core
; Query enabled processor count
mov rcx, [mp_proto_ptr]
lea rdx, [mp_total_procs]
lea r8, [mp_enabled_procs]
call [rcx + MP_GET_NUM_PROCS]
test rax, rax
jnz .single_core
mov rax, [mp_enabled_procs]
cmp rax, 2
jb .single_core
mov [mp_num_workers], eax
; Create dummy WaitEvent so StartupAllAPs runs non-blocking
xor rcx, rcx ; Type = 0
mov rdx, 8 ; TPL_CALLBACK
xor r8, r8 ; NotifyFunction = NULL
xor r9, r9 ; NotifyContext = NULL
lea rax, [mp_wait_event]
mov [rsp + 0x20], rax ; 5th arg: *Event
call [rbx + BS_CREATE_EVENT]
test rax, rax
jnz .single_core
; Launch all APs into ap_worker_loop (returns immediately)
mov dword [mp_next_id], 1 ; BSP is worker 0; APs claim 1..N-1
mov dword [mp_workers_ready], 0
mov rcx, [mp_proto_ptr]
lea rdx, [ap_worker_loop] ; Procedure
xor r8, r8 ; SingleThread = FALSE (parallel)
mov r9, [mp_wait_event] ; WaitEvent != NULL -> non-blocking
mov qword [rsp + 0x20], 0 ; TimeoutInMicroSeconds = 0 (infinite)
mov qword [rsp + 0x28], 0 ; ProcedureArgument = NULL
mov qword [rsp + 0x30], 0 ; FailedCpuList = NULL
call [rcx + MP_STARTUP_ALL_APS]
test rax, rax
jnz .single_core
; Wait until all N-1 APs have enabled AVX and entered the spin loop
mov eax, [mp_num_workers]
dec eax
.wait_ready:
cmp [mp_workers_ready], eax
je .done
pause
jmp .wait_ready
.single_core:
mov dword [mp_num_workers], 1
.done:
mov eax, [mp_num_workers]
add rsp, 0x40
pop rbx
ret
; -----------------------------------------------------------------------------
; ap_worker_loop: Entry point executed concurrently by every AP
; -----------------------------------------------------------------------------
ap_worker_loop:
push rbx
push rbp
push r12
push r13
sub rsp, 0x28 ; 16-byte aligned + 32B shadow
call enable_avx_on_core
; Claim dense worker ID (1 .. N-1) without calling UEFI from APs
mov r12d, 1
lock xadd [mp_next_id], r12d ; r12d = worker_id
mov r13, [mp_job_epoch] ; r13 = last seen epoch
lock inc dword [mp_workers_ready]
.spin:
mov rax, [mp_job_epoch]
cmp rax, r13
jne .run_job
pause
jmp .spin
.run_job:
mov r13, rax
cmp dword [mp_job_type], JOB_EXIT
je .exit
mov ecx, r12d
call mp_execute_shard
lock inc dword [mp_workers_done]
jmp .spin
.exit:
add rsp, 0x28
pop r13
pop r12
pop rbp
pop rbx
ret
; -----------------------------------------------------------------------------
; mp_execute_shard: Run this worker's slice of the current parallel job
; IN: ECX = worker_id (0 = BSP, 1..N-1 = APs)
; -----------------------------------------------------------------------------
mp_execute_shard:
push rbx
push rbp
push r12
push r13
push r14
push r15
sub rsp, 0x48 ; 16-byte aligned; shadow + 3 stack args
mov r12d, ecx ; r12 = worker_id
mov r13d, [mp_num_workers] ; r13 = num_workers
mov eax, [mp_job_type]
cmp eax, JOB_MATVEC
je .do_matvec
cmp eax, JOB_DELTANET
je .do_deltanet
jmp .ret
.do_matvec:
; BSP (worker 0) also takes UEFI timer/USB/SNP interrupts, so it gets half the
; rows of an AP: shares are 1,2,2,...,2 and W = 2N-1 (N=1 -> W=1, whole range).
; start_row = rows * cum(id) / W with cum(0)=0, cum(id)=2*id-1
; end_row = rows * (2*id+1) / W
mov rbx, [mp_arg_rows]
lea r15, [r13 + r13 - 1] ; r15 = W
xor eax, eax
test r12d, r12d
jz .cum_ready
lea rax, [r12 + r12 - 1] ; cum(id) for id >= 1
.cum_ready:
imul rax, rbx
xor edx, edx
div r15
mov r14, rax ; r14 = start_row
lea rax, [r12 + r12 + 1]
imul rax, rbx
xor edx, edx
div r15
sub rax, r14 ; rax = rows for this worker
jz .ret
mov r9, rax ; arg4: rows
; W_shard = W_base + start_row * n_blocks * 34
mov r10, [mp_arg_nblocks]
mov rax, r14
imul rax, r10
imul rax, 34
add rax, [mp_arg_w]
mov rcx, rax ; arg1: W_shard
mov rdx, [mp_arg_x] ; arg2: x_q8
lea r8, [r14 * 4]
add r8, [mp_arg_y] ; arg3: y_shard
mov [rsp + 0x20], r10 ; arg5: n_blocks
call matvec_q8_0_avx2
jmp .ret
.do_deltanet:
; Shard 16 DeltaNet heads evenly across workers
mov rax, 16
imul rax, r12
xor edx, edx
div r13
mov r14, rax ; r14 = start_head
lea rax, [r12 + 1]
shl rax, 4 ; * 16
xor edx, edx
div r13
mov r15, rax ; r15 = end_head
cmp r14, r15
jae .ret
.head_loop:
; Per-head strides: S = 64 KiB (h << 16), q/k/v/o = 512 B (h << 9)
mov rcx, r14
shl rcx, 16
add rcx, [mp_arg_dn_s] ; arg1: S_head
mov rbx, r14
shl rbx, 9
mov rdx, [mp_arg_dn_q]
add rdx, rbx ; arg2: q_head
mov r8, [mp_arg_dn_k]
add r8, rbx ; arg3: k_head
mov r9, [mp_arg_dn_v]
add r9, rbx ; arg4: v_head
mov rax, [mp_arg_dn_o]
add rax, rbx
mov [rsp + 0x20], rax ; arg5: o_head
mov rax, [mp_arg_dn_g]
mov eax, [rax + r14 * 4]
mov [rsp + 0x28], eax ; arg6: float g[h]
mov rax, [mp_arg_dn_beta]
mov eax, [rax + r14 * 4]
mov [rsp + 0x30], eax ; arg7: float beta[h]
call deltanet_step_head_avx2
inc r14
cmp r14, r15
jb .head_loop
.ret:
add rsp, 0x48
pop r15
pop r14
pop r13
pop r12
pop rbp
pop rbx
ret
; -----------------------------------------------------------------------------
; BSP Dispatch Wrappers (populate job -> wake APs -> run shard 0 -> barrier)
; -----------------------------------------------------------------------------
mp_run_barrier:
sub rsp, 0x28
mov dword [mp_workers_done], 0
lock inc qword [mp_job_epoch] ; Release barrier + wake APs
xor ecx, ecx ; BSP executes worker_id = 0
call mp_execute_shard
mov eax, [mp_num_workers]
dec eax
.wait_done:
cmp [mp_workers_done], eax
je .all_done
pause
jmp .wait_done
.all_done:
add rsp, 0x28
ret
; mp_matvec_q8_0(RCX=y, RDX=W, R8=x_q8, R9=rows, [rsp+0x28]=n_blocks)
mp_matvec_q8_0:
mov rax, [rsp + 0x28]
mov [mp_arg_y], rcx
mov [mp_arg_w], rdx
mov [mp_arg_x], r8
mov [mp_arg_rows], r9
mov [mp_arg_nblocks], rax
mov dword [mp_job_type], JOB_MATVEC
jmp mp_run_barrier
; mp_deltanet_heads(RCX=S_layer, RDX=q, R8=k, R9=v, [rsp+0x28]=o, [rsp+0x30]=g, [rsp+0x38]=beta)
mp_deltanet_heads:
mov [mp_arg_dn_s], rcx
mov [mp_arg_dn_q], rdx
mov [mp_arg_dn_k], r8
mov [mp_arg_dn_v], r9
mov rax, [rsp + 0x28]
mov [mp_arg_dn_o], rax
mov rax, [rsp + 0x30]
mov [mp_arg_dn_g], rax
mov rax, [rsp + 0x38]
mov [mp_arg_dn_beta], rax
mov dword [mp_job_type], JOB_DELTANET
jmp mp_run_barrier
; --- .data (64-byte cache-line aligned to prevent false sharing) -------------
section .data
align 64
guid_mp_services:
dd 0x3fdda605
dw 0xa76e, 0x4f46
db 0xad, 0x29, 0x12, 0xf4, 0x53, 0x1b, 0x3d, 0x08
mp_proto_ptr: dq 0
mp_total_procs: dq 0
mp_enabled_procs: dq 0
mp_wait_event: dq 0
mp_num_workers: dd 1
mp_next_id: dd 1
mp_workers_ready: dd 0
align 64
mp_job_epoch: dq 0 ; Own cache line (read-mostly spin)
align 64
mp_workers_done: dd 0 ; Own cache line (contended atomic)
align 64
mp_job_type: dd 0
mp_arg_w: dq 0
mp_arg_x: dq 0
mp_arg_y: dq 0
mp_arg_rows: dq 0
mp_arg_nblocks: dq 0
mp_arg_dn_s: dq 0
mp_arg_dn_q: dq 0
mp_arg_dn_k: dq 0
mp_arg_dn_v: dq 0
mp_arg_dn_o: dq 0
mp_arg_dn_g: dq 0
mp_arg_dn_beta: dq 0
section .text
