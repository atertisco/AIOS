; =============================================================================
; main.asm - AIOS application layer: UEFI init, model loader, console chat loop,
;            ChatML prompt builder, sampler.   Microsoft x64 ABI throughout.
; Output goes through EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL (UTF-16), input through
; EFI_SIMPLE_TEXT_INPUT_PROTOCOL, so it works with any firmware console (GOP
; text, serial redirection, USB keyboard) without a hand-rolled font.
; =============================================================================
%define BS_WAIT_FOR_EVENT 0x60
%define BS_STALL 0xF8
%define BS_FREE_PAGES 0x30

%define FILE_SET_POSITION 0x38
%define SFS_OPEN_VOLUME 0x08
%define FILE_OPEN 0x08
%define FILE_CLOSE 0x10
%define FILE_READ 0x20
%define LIP_DEVICE_HANDLE 0x18

%define LINE_MAX 2000
%define SYS_MAX 3000
%define IM_START 248045
%define IM_END 248046
%define EOT 248044
%define THINK_OPEN 248068
%define THINK_CLOSE 248069
%define LOAD_CHUNK 0x400000

; ---- arena layout (offsets from arena_base; everything 4 KiB aligned) -------
%define AR_RT 0x0000
%define AR_X 0x1000
%define AR_XNORM 0x2000
%define AR_XQ8 0x3000
%define AR_ATTN 0x4000
%define AR_QKVZ 0x5000
%define AR_BA 0xD000
%define AR_G 0xE000
%define AR_BETA 0xF000
%define AR_MIXO 0x10000
%define AR_MLPG 0x12000
%define AR_MLPU 0x16000
%define AR_LOGITS 0x1A000                 ; 248320*4 = 0xF2800 -> 0xF3000
%define AR_IDS 0x10D000                   ; uint32[16384]
%define AR_SEEN 0x11D000                  ; uint8[248320] -> 0x3D000
%define AR_ZERO_END 0x15A000              ; end of region zeroed at start
%define AR_DNST 0x15A000                  ; 18 MiB
%define AR_DNCONV (AR_DNST + 0x1200000)   ; 18*73728 -> 0x144000
%define AR_KV (AR_DNCONV + 0x144000)      ; 6 * 32 MiB
%define AR_TOTAL (AR_KV + 6 * GQA_KV_LAYER_B)
%define AR_PAGES (AR_TOTAL / 4096 + 1)
%define AR_STATE_ZERO (AR_KV - AR_DNST)   ; DN states + conv rings

; =============================================================================
; efi_main (entry point)
; =============================================================================
efi_main:
PROLOGUE
mov [image_handle], rcx
mov [sys_table], rdx
mov rax, [rdx + ST_BOOT_SERVICES]
mov [bs], rax
mov rax, [rdx + ST_CON_OUT]
mov [conout], rax
mov rax, [rdx + ST_CON_IN]
mov [conin], rax
xor ecx, ecx
xor edx, edx
xor r8d, r8d
xor r9d, r9d
BSCALL BS_SET_WATCHDOG_TIMER
%ifndef HOSTED
%ifndef NO_MODESET
call set_best_mode
%endif
%ifndef NO_GOPCON
call gcon_init
%endif
%endif
cmp dword [gc_active], 0
jne .no_clear
mov rcx, [conout]
mov rax, [rcx + 0x30] ; ClearScreen
call rax
.no_clear:
lea rsi, [s_banner]
call puts
%ifndef HOSTED
call print_grid
%endif
; ---- CPU features ----------------------------------------------------------
call cpu_check
test eax, eax
jz .cpu_ok
lea rsi, [s_nocpu]
call puts
jmp .wait_exit
.cpu_ok:
%ifndef HOSTED
call enable_avx_on_core
%endif
%ifdef USE_MP
mov rcx, [bs]
call mp_init
mov [n_workers], eax
lea rsi, [s_mp]
call puts
mov eax, [n_workers]
call print_u32
lea rsi, [s_mp2]
call puts
%endif
; ---- calibrate TSC (100 ms) -------------------------------------------------
rdtsc
shl rdx, 32
or rax, rdx
mov r12, rax
mov ecx, 100000
BSCALL BS_STALL
rdtsc
shl rdx, 32
or rax, rdx
sub rax, r12
mov [tsc_per_100ms], rax
; seed RNG from TSC
rdtsc
shl rdx, 32
or rax, rdx
or rax, 1
mov rcx, 0x9E3779B97F4A7C15
imul rax, rcx
mov [rng], rax
; ---- load model --------------------------------------------------------------
call load_model
test eax, eax
jnz .fatal
; ---- allocate + prepare runtime arena ---------------------------------------
call arena_init
test eax, eax
jnz .fatal
; newline token id
mov rcx, [model_base]
lea rdx, [s_nl]
mov r8d, 1
lea r9, [tmp_ids]
call pretok_encode
test eax, eax
jz .fatal
mov eax, [tmp_ids]
mov [nl_id], eax
call state_reset
%ifndef HOSTED
call net_setup
%endif
lea rsi, [s_ready]
call puts
; =============================================================================
; main loop
; =============================================================================
.chat_loop:
call net_end_reply
lea rsi, [s_prompt]
call puts
call console_readline
mov r12d, eax ; len
cmp byte [net_pend], 0
je .nopend
mov byte [net_pend], 0
mov dword [net_out_n], 0
mov byte [net_reply], 1
.nopend:
cmp eax, -1
je .exit_ok
test eax, eax
jz .chat_loop
cmp byte [line_buf], '/'
jne .normal
call handle_command ; eax = 1 -> quit
test eax, eax
jnz .exit_ok
jmp .chat_loop
.normal:
mov ecx, r12d
call build_prompt
call run_turn
jmp .chat_loop
.fatal:
lea rsi, [s_fatal]
call puts
.wait_exit:
call console_readline
.exit_ok:
xor eax, eax
EPILOGUE

; -----------------------------------------------------------------------------
; cpu_check: EAX = 0 if AVX2 + FMA + F16C + XSAVE are present
; -----------------------------------------------------------------------------
cpu_check:
push rbx
%ifdef HOSTED
xor eax, eax
pop rbx
ret
%else
mov eax, 1
xor ecx, ecx
cpuid
mov r8d, ecx
and r8d, (1 << 12) | (1 << 26) | (1 << 28) | (1 << 29)
cmp r8d, (1 << 12) | (1 << 26) | (1 << 28) | (1 << 29)
jne .bad
mov eax, 7
xor ecx, ecx
cpuid
bt ebx, 5
jnc .bad
xor eax, eax
pop rbx
ret
.bad:
mov eax, 1
pop rbx
ret
%endif

; -----------------------------------------------------------------------------
; load_model: opens \qwen35.asmbin on the boot volume and reads it in 4 MiB chunks
; OUT: EAX = 0 on success; model_base / model_size set
; -----------------------------------------------------------------------------
load_model:
PROLOGUE
lea rsi, [s_loading]
call puts
mov rcx, [image_handle]
lea rdx, [guid_loaded_image]
lea r8, [lip_ptr]
BSCALL BS_HANDLE_PROTOCOL
test rax, rax
jnz .err_fs
mov rax, [lip_ptr]
mov rcx, [rax + LIP_DEVICE_HANDLE]
lea rdx, [guid_sfs]
lea r8, [sfs_ptr]
BSCALL BS_HANDLE_PROTOCOL
test rax, rax
jnz .err_fs
mov rcx, [sfs_ptr]
lea rdx, [root_ptr]
call [rcx + SFS_OPEN_VOLUME]
test rax, rax
jnz .err_fs
mov rcx, [root_ptr]
lea rdx, [file_ptr]
lea r8, [filename_utf16]
mov r9d, 1 ; EFI_FILE_MODE_READ
mov qword [rsp + 0x20], 0
call [rcx + FILE_OPEN]
test rax, rax
jnz .err_open
; ---- read the 4 KiB header ---------------------------------------------------
mov qword [read_size], 4096
mov rcx, [file_ptr]
lea rdx, [read_size]
lea r8, [hdr_tmp]
call [rcx + FILE_READ]
test rax, rax
jnz .err_read
cmp dword [hdr_tmp], 0x41353351 ; "Q35A"
jne .err_magic
mov rax, [hdr_tmp + HDR_TOTAL_SIZE]
mov [model_size], rax
add rax, 4095
shr rax, 12
mov r13, rax ; pages
xor ecx, ecx ; AllocateAnyPages
mov edx, 2 ; EfiLoaderData
mov r8, r13
lea r9, [model_base]
BSCALL BS_ALLOCATE_PAGES
test rax, rax
jnz .err_mem
mov rcx, [file_ptr]
xor edx, edx
call [rcx + FILE_SET_POSITION]
test rax, rax
jnz .err_read
mov r12, [model_base] ; dst
mov r14, [model_size] ; remaining
xor r15d, r15d ; loaded
.rd_loop:
test r14, r14
jz .rd_done
mov rax, r14
cmp rax, LOAD_CHUNK
jbe .sz_ok
mov eax, LOAD_CHUNK
.sz_ok:
mov [read_size], rax
mov rcx, [file_ptr]
lea rdx, [read_size]
mov r8, r12
call [rcx + FILE_READ]
test rax, rax
jnz .err_read
mov rax, [read_size]
test rax, rax
jz .err_read
add r12, rax
add r15, rax
sub r14, rax
; progress: "\rLoading model... NN%"
mov rax, r15
imul rax, 100
xor edx, edx
div qword [model_size]
cmp eax, [last_pct]
je .rd_loop
mov [last_pct], eax
lea rsi, [s_progress]
call puts
mov eax, [last_pct]
call print_u32
lea rsi, [s_pct]
call puts
jmp .rd_loop
.rd_done:
mov rcx, [file_ptr]
call [rcx + FILE_CLOSE]
call load_sysprompt
mov rcx, [root_ptr]
call [rcx + FILE_CLOSE]
mov rax, [model_base]
mov ecx, [rax + HDR_VOCAB_SIZE]
mov [vocab], ecx
lea rsi, [s_loaded]
call puts
xor eax, eax
EPILOGUE
.err_fs:
lea rsi, [e_fs]
jmp .fail
.err_open:
lea rsi, [e_open]
jmp .fail
.err_read:
lea rsi, [e_read]
jmp .fail
.err_magic:
lea rsi, [e_magic]
jmp .fail
.err_mem:
lea rsi, [e_mem]
.fail:
call puts
mov eax, 1
EPILOGUE

; load_sysprompt: optional "system.txt" (UTF-8) from the volume root -> sys_buf / sys_len
load_sysprompt:
PROLOGUE
mov dword [sys_len], 0
mov rcx, [root_ptr]
lea rdx, [file_ptr]
lea r8, [sysname_utf16]
mov r9d, 1
mov qword [rsp + 0x20], 0
call [rcx + FILE_OPEN]
test rax, rax
jnz .d
mov qword [read_size], SYS_MAX
mov rcx, [file_ptr]
lea rdx, [read_size]
lea r8, [sys_buf]
call [rcx + FILE_READ]
mov rbx, [read_size]
test rax, rax
jz .rd
xor ebx, ebx
.rd:
mov rcx, [file_ptr]
call [rcx + FILE_CLOSE]
lea rsi, [sys_buf]
cmp ebx, 3
jb .trim
cmp byte [rsi], 0xEF ; UTF-8 byte order mark
jne .trim
cmp byte [rsi + 1], 0xBB
jne .trim
cmp byte [rsi + 2], 0xBF
jne .trim
lea rdi, [sys_buf]
lea rsi, [sys_buf + 3]
sub ebx, 3
mov ecx, ebx
rep movsb
lea rsi, [sys_buf]
.trim:
test ebx, ebx
jz .set
movzx eax, byte [rsi + rbx - 1]
cmp eax, 32
ja .set
dec ebx
jmp .trim
.set:
mov [sys_len], ebx
mov byte [rsi + rbx], 0
test ebx, ebx
jz .d
lea rsi, [s_sys_a]
call puts
mov eax, [sys_len]
call print_u32
lea rsi, [s_sys_b]
call puts
.d:
EPILOGUE

; -----------------------------------------------------------------------------
; arena_init: allocate the runtime arena, zero the state areas, fill RuntimeState
; -----------------------------------------------------------------------------
arena_init:
PROLOGUE
xor ecx, ecx
mov edx, 2
mov r8d, AR_PAGES
lea r9, [arena_base]
BSCALL BS_ALLOCATE_PAGES
test rax, rax
jnz .fail
mov rdi, [arena_base]
mov ecx, AR_ZERO_END / 8
xor eax, eax
rep stosq
mov rbx, [arena_base]
lea rax, [rbx + AR_X]
mov [rbx + RT_X], rax
lea rax, [rbx + AR_XNORM]
mov [rbx + RT_X_NORM], rax
lea rax, [rbx + AR_XQ8]
mov [rbx + RT_X_Q8], rax
lea rax, [rbx + AR_ATTN]
mov [rbx + RT_ATTN_OUT], rax
lea rax, [rbx + AR_QKVZ]
mov [rbx + RT_QKVZ], rax
lea rax, [rbx + AR_BA]
mov [rbx + RT_BA], rax
lea rax, [rbx + AR_G]
mov [rbx + RT_G_DECAY], rax
lea rax, [rbx + AR_BETA]
mov [rbx + RT_BETA_GATE], rax
lea rax, [rbx + AR_MIXO]
mov [rbx + RT_MIX_O], rax
lea rax, [rbx + AR_MLPG]
mov [rbx + RT_MLP_GATE], rax
lea rax, [rbx + AR_MLPU]
mov [rbx + RT_MLP_UP], rax
lea rax, [rbx + AR_LOGITS]
mov [rbx + RT_LOGITS], rax
lea rax, [rbx + AR_DNST]
mov [rbx + RT_DN_STATES], rax
lea rax, [rbx + AR_DNCONV]
mov [rbx + RT_DN_CONV], rax
lea rax, [rbx + AR_KV]
mov [rbx + RT_GQA_KV_CACHE], rax
mov qword [rbx + RT_NEED_LOGITS], 0
lea rax, [rbx + AR_IDS]
mov [ids_ptr], rax
lea rax, [rbx + AR_SEEN]
mov [seen_ptr], rax
xor eax, eax
EPILOGUE
.fail:
lea rsi, [e_mem]
call puts
mov eax, 1
EPILOGUE

; -----------------------------------------------------------------------------
; state_reset: clear DeltaNet states + conv rings, pos = 0
; -----------------------------------------------------------------------------
state_reset:
PROLOGUE
mov rdi, [arena_base]
add rdi, AR_DNST
mov ecx, AR_STATE_ZERO / 8
xor eax, eax
rep stosq
mov dword [pos], 0
EPILOGUE

; -----------------------------------------------------------------------------
; fwd_step: ECX = token, EDX = need_logits (0/1). Runs one forward step at [pos], pos++.
; -----------------------------------------------------------------------------
fwd_step:
PROLOGUE
mov eax, [pos]
cmp eax, GQA_MAX_SEQ
jae .full
mov rbx, [arena_base]
mov r8d, ecx
movsxd rdx, edx
mov [rbx + RT_NEED_LOGITS], rdx
mov rcx, [model_base]
mov rdx, rbx
mov r9d, eax
call qwen35_forward_token
inc dword [pos]
.full:
EPILOGUE

; =============================================================================
; Console output
; =============================================================================
; out_put_cp: EAX = Unicode code point -> UTF-16 buffer ("\n" becomes CR LF)
out_put_cp:
PROLOGUE
mov ebx, eax
cmp byte [net_reply], 0
je .nt
call net_tap
.nt:
cmp dword [out16_n], 2040
jb .room
call out_flush
.room:
cmp ebx, 10
jne .not_nl
mov edx, [out16_n]
lea rcx, [out16]
mov word [rcx + rdx*2], 13
inc edx
mov [out16_n], edx
.not_nl:
cmp ebx, 0x10000
jb .bmp
mov eax, ebx
sub eax, 0x10000
mov ecx, eax
shr ecx, 10
add ecx, 0xD800
and eax, 0x3FF
add eax, 0xDC00
mov edx, [out16_n]
lea r8, [out16]
mov [r8 + rdx*2], cx
mov [r8 + rdx*2 + 2], ax
add edx, 2
mov [out16_n], edx
jmp .done
.bmp:
mov edx, [out16_n]
lea r8, [out16]
mov [r8 + rdx*2], bx
inc edx
mov [out16_n], edx
.done:
EPILOGUE

out_flush:
PROLOGUE
cmp byte [net_reply], 0
je .nn
call net_flush_out
.nn:
mov eax, [out16_n]
test eax, eax
jz .done
cmp dword [gc_active], 0
jne .gfx
lea rcx, [out16]
mov word [rcx + rax*2], 0
mov dword [out16_n], 0
mov rax, [conout]
mov rdx, rcx
mov rcx, rax
call [rax + 8] ; OutputString
jmp .done
.gfx:
mov r13d, eax
mov dword [out16_n], 0
lea r12, [out16]
.gl:
movzx eax, word [r12]
add r12, 2
dec r13d
cmp eax, 0xD800
jb .put
cmp eax, 0xDC00
jae .put
test r13d, r13d ; high surrogate + low surrogate -> one replacement glyph
jz .put
add r12, 2
dec r13d
mov eax, 0xFFFD
.put:
call gcon_putcp
test r13d, r13d
jnz .gl
.done:
EPILOGUE

; puts: RSI = ASCII z-string
puts:
PROLOGUE
.l:
movzx eax, byte [rsi]
test al, al
jz .d
inc rsi
call out_put_cp
jmp .l
.d:
call out_flush
EPILOGUE

; print_milli: EAX = signed value in thousandths -> "-12.345"
print_milli:
PROLOGUE
mov ebx, eax
test ebx, ebx
jns .pos
neg ebx
lea rsi, [s_minus]
call puts
.pos:
mov eax, ebx
xor edx, edx
mov ecx, 1000
div ecx
mov r12d, edx
call print_u32
lea rsi, [s_dot]
call puts
cmp r12d, 100
jae .d2
lea rsi, [s_zero]
call puts
.d2:
cmp r12d, 10
jae .d3
lea rsi, [s_zero]
call puts
.d3:
mov eax, r12d
call print_u32
EPILOGUE

; print_u32: EAX = value
print_u32:
PROLOGUE
lea rdi, [numbuf + 15]
mov byte [rdi], 0
mov ecx, 10
test eax, eax
jnz .dl
dec rdi
mov byte [rdi], '0'
jmp .pr
.dl:
xor edx, edx
div ecx
add dl, '0'
dec rdi
mov [rdi], dl
test eax, eax
jnz .dl
.pr:
mov rsi, rdi
call puts
EPILOGUE

; emit_utf8: RSI = bytes, EDX = length. UTF-8 reassembly across calls (partial
; code points at the end of a token are kept in u8_acc / u8_left).
emit_utf8:
PROLOGUE
mov r12, rsi
mov r13d, edx
.next:
test r13d, r13d
jz .end
movzx ebx, byte [r12]
inc r12
dec r13d
cmp dword [u8_left], 0
je .lead
mov eax, ebx
and eax, 0xC0
cmp eax, 0x80
jne .bad_cont
mov eax, [u8_acc]
shl eax, 6
and ebx, 0x3F
or eax, ebx
mov [u8_acc], eax
dec dword [u8_left]
jnz .next
call out_put_cp
jmp .next
.bad_cont:
mov dword [u8_left], 0
mov eax, 0xFFFD
call out_put_cp
.lead:
cmp ebx, 0x80
jb .ascii
cmp ebx, 0xC2
jb .invalid
cmp ebx, 0xE0
jb .two
cmp ebx, 0xF0
jb .three
cmp ebx, 0xF5
jb .four
.invalid:
mov eax, 0xFFFD
call out_put_cp
jmp .next
.ascii:
mov eax, ebx
call out_put_cp
jmp .next
.two:
and ebx, 0x1F
mov dword [u8_left], 1
mov [u8_acc], ebx
jmp .next
.three:
and ebx, 0x0F
mov dword [u8_left], 2
mov [u8_acc], ebx
jmp .next
.four:
and ebx, 0x07
mov dword [u8_left], 3
mov [u8_acc], ebx
jmp .next
.end:
call out_flush
EPILOGUE

; emit_token: ECX = token id -> decode via vocab table, skip special/control tokens
emit_token:
PROLOGUE
mov edx, ecx
mov rcx, [model_base]
call bpe_decode_token
test rax, rax
jz .done
test r8d, 1
jnz .done
mov rsi, rax
call emit_utf8
.done:
EPILOGUE

; =============================================================================
; Console input
; =============================================================================
; console_readline -> EAX = byte length of line_buf (NUL terminated); -1 never (blocks)
console_readline:
PROLOGUE
xor r12d, r12d
.wait:
mov ecx, 1
call gcon_cursor
mov rax, [conin]
mov rcx, [rax + 0x10] ; WaitForKey event
lea rdx, [net_evts]
mov [rdx], rcx
mov ecx, 1
cmp qword [net_on], 0
je .w1
mov rax, [net_timer] ; second event: 20 ms poll timer for the network
mov [rdx + 8], rax
mov ecx, 2
.w1:
mov qword [key_idx], 0
lea r8, [key_idx]
BSCALL BS_WAIT_FOR_EVENT
xor ecx, ecx
call gcon_cursor
cmp qword [key_idx], 1
jne .read
test r12d, r12d
jnz .wait ; the user is typing: leave network input queued
call net_take_line
test eax, eax
jz .wait
mov r12d, eax
jmp .enter
.read:
mov rax, [conin]
mov rcx, rax
lea rdx, [key_buf]
call [rax + 8] ; ReadKeyStroke
test rax, rax
jnz .wait
movzx eax, word [key_buf + 2]
test eax, eax
jz .special
cmp eax, 13
je .enter
cmp eax, 8
je .bs
cmp eax, 0x20
jb .read
cmp eax, 0xD800
jb .printable
cmp eax, 0xE000
jb .read ; lone surrogate: ignore
.printable:
cmp r12d, LINE_MAX - 4
jae .read
mov ebx, eax
lea rdi, [line_buf]
cmp ebx, 0x80
jb .u1
cmp ebx, 0x800
jb .u2
mov eax, ebx
shr eax, 12
or eax, 0xE0
mov [rdi + r12], al
mov eax, ebx
shr eax, 6
and eax, 0x3F
or eax, 0x80
mov [rdi + r12 + 1], al
mov eax, ebx
and eax, 0x3F
or eax, 0x80
mov [rdi + r12 + 2], al
add r12d, 3
jmp .echo
.u2:
mov eax, ebx
shr eax, 6
or eax, 0xC0
mov [rdi + r12], al
mov eax, ebx
and eax, 0x3F
or eax, 0x80
mov [rdi + r12 + 1], al
add r12d, 2
jmp .echo
.u1:
mov [rdi + r12], bl
inc r12d
.echo:
mov eax, ebx
call out_put_cp
call out_flush
jmp .read
.special: ; scroll-back keys: PgUp 9, PgDn 0x0A, Home 5, End 6, Up 1, Down 2
movzx eax, word [key_buf]
mov ecx, [gc_rows]
dec ecx
cmp eax, 9
je .sv
neg ecx
cmp eax, 0x0A
je .sv
mov ecx, 100000
cmp eax, 5
je .sv
mov ecx, -100000
cmp eax, 6
je .sv
mov ecx, 3
cmp eax, 1
je .sv
mov ecx, -3
cmp eax, 2
jne .read
.sv:
call gcon_view_delta
jmp .read
.bs:
test r12d, r12d
jz .read
lea rdi, [line_buf]
dec r12d
.bs_pop:
test r12d, r12d
jz .bs_echo
mov al, [rdi + r12]
and al, 0xC0
cmp al, 0x80
jne .bs_echo
dec r12d
jmp .bs_pop
.bs_echo:
mov eax, 8
call out_put_cp
mov eax, 32
call out_put_cp
mov eax, 8
call out_put_cp
call out_flush
jmp .read
.enter:
lea rdi, [line_buf]
mov byte [rdi + r12], 0
mov eax, 10
call out_put_cp
call out_flush
mov eax, r12d
EPILOGUE

; poll_stop: EAX = 1 if ESC pressed (non-blocking)
poll_stop:
PROLOGUE
xor ebx, ebx
.again:
mov rax, [conin]
mov rcx, rax
lea rdx, [key_buf]
call [rax + 8]
test rax, rax
jnz .done
cmp word [key_buf], 0x17 ; ScanCode ESC
jne .again
mov ebx, 1
jmp .again
.done:
mov eax, ebx
EPILOGUE

; =============================================================================
; Prompt construction (ChatML + empty think block, non-thinking mode)
; build_prompt: ECX = byte length of line_buf. Fills ids[], n_ids.
; =============================================================================
build_prompt:
PROLOGUE
mov r14d, ecx ; user text length
mov [prompt_len], ecx
mov r15, [ids_ptr]
xor ebx, ebx ; n
cmp dword [pos], 0 ; fresh conversation: the system prompt goes first
jne .nosys
cmp dword [sys_len], 0
je .nosys
mov dword [r15 + rbx*4], IM_START
inc ebx
lea rdx, [s_system]
mov r8d, 7
call .enc ; "system\n"
lea rdx, [sys_buf]
mov r8d, [sys_len]
call .enc
mov dword [r15 + rbx*4], IM_END
inc ebx
lea rdx, [s_nl]
mov r8d, 1
call .enc
.nosys:
mov dword [r15 + rbx*4], IM_START
inc ebx
lea rdx, [s_user]
mov r8d, 5
call .enc ; "user\n"
lea rdx, [line_buf]
mov r8d, r14d
call .enc
mov dword [r15 + rbx*4], IM_END
inc ebx
lea rdx, [s_nl]
mov r8d, 1
call .enc
mov dword [r15 + rbx*4], IM_START
inc ebx
lea rdx, [s_assistant]
mov r8d, 10
call .enc ; "assistant\n"
mov dword [r15 + rbx*4], THINK_OPEN
inc ebx
lea rdx, [s_nlnl]
mov r8d, 2
call .enc
mov dword [r15 + rbx*4], THINK_CLOSE
inc ebx
lea rdx, [s_nlnl]
mov r8d, 2
call .enc
mov [n_ids], ebx
EPILOGUE
.enc: ; RDX = text, R8 = len -> appends to ids[ebx..]
sub rsp, 0x28
mov rcx, [model_base]
lea r9, [r15 + rbx*4]
call pretok_encode
add ebx, eax
add rsp, 0x28
ret

; =============================================================================
; run_turn: prefill ids[], generate until <|im_end|>/limit/ESC, keep state in sync
; =============================================================================
run_turn:
PROLOGUE
mov eax, [pos]
add eax, [n_ids]
add eax, [max_new]
add eax, 8
cmp eax, GQA_MAX_SEQ
jbe .ctx_ok
lea rsi, [s_ctxfull]
call puts
call state_reset
mov ecx, [prompt_len]
call build_prompt ; rebuild so the system prompt is included again
.ctx_ok:
mov r15, [ids_ptr]
mov r13d, [n_ids]
dec r13d ; last index
xor r12d, r12d
.prefill:
cmp r12d, r13d
jae .last
mov ecx, [r15 + r12*4]
xor edx, edx
call fwd_step
inc r12d
jmp .prefill
.last:
mov ecx, [r15 + r13*4]
mov edx, 1
call fwd_step
; ---- generation ---------------------------------------------------------------
mov dword [gen_count], 0
call pen_reset
mov dword [u8_left], 0
rdtsc
shl rdx, 32
or rax, rdx
mov [gen_t0], rax
.gen:
call sample_token
mov ebx, eax
cmp ebx, IM_END
je .end
cmp ebx, EOT
je .end
mov ecx, ebx
call pen_note
mov ecx, ebx
call emit_token
inc dword [gen_count]
call poll_stop
test eax, eax
jnz .stopped
mov eax, [max_new]
cmp [gen_count], eax
jae .end
cmp dword [pos], GQA_MAX_SEQ - 4
jae .end
mov ecx, ebx
mov edx, 1
call fwd_step
jmp .gen
.stopped:
lea rsi, [s_stopped]
call puts
.end:
rdtsc
shl rdx, 32
or rax, rdx
sub rax, [gen_t0]
mov [gen_dt], rax
; keep the KV / recurrent state identical to the chat template: <|im_end|> "\n"
cmp dword [pos], GQA_MAX_SEQ - 2
jae .stats
mov ecx, IM_END
xor edx, edx
call fwd_step
mov ecx, [nl_id]
xor edx, edx
call fwd_step
.stats:
lea rsi, [s_stat1]
call puts
mov eax, [gen_count]
call print_u32
lea rsi, [s_stat2]
call puts
; tok/s x10 = tokens * 100 * tsc_per_100ms / dt
mov rax, [gen_dt]
test rax, rax
jz .nostat
mov rcx, rax
mov eax, [gen_count]
imul rax, 100
imul rax, [tsc_per_100ms]
xor edx, edx
div rcx
xor edx, edx
mov ecx, 10
div ecx ; eax = integer part, edx = tenth
mov ebx, edx
call print_u32
lea rsi, [s_dot]
call puts
mov eax, ebx
call print_u32
.nostat:
lea rsi, [s_stat3]
call puts
EPILOGUE

; =============================================================================
; Sampler
; =============================================================================
pen_reset:
PROLOGUE
mov ecx, [pen_n]
lea rdx, [pen_list]
mov rsi, [seen_ptr]
test ecx, ecx
jz .d
.l:
mov eax, [rdx]
mov byte [rsi + rax], 0
add rdx, 4
dec ecx
jnz .l
.d:
mov dword [pen_n], 0
EPILOGUE

; pen_note: ECX = token id (distinct tokens receive the presence penalty once)
pen_note:
mov rsi, [seen_ptr]
mov eax, ecx
cmp byte [rsi + rax], 0
jne .d
mov byte [rsi + rax], 1
mov edx, [pen_n]
cmp edx, 4096
jae .d
lea r8, [pen_list]
mov [r8 + rdx*4], ecx
inc edx
mov [pen_n], edx
.d:
ret

; sample_token -> EAX = token id
sample_token:
PROLOGUE
mov rax, [arena_base]
mov rsi, [rax + RT_LOGITS]
mov ecx, [pen_n]
lea rdx, [pen_list]
movss xmm1, [presence]
test ecx, ecx
jz .nopen
.pl:
mov eax, [rdx]
movss xmm0, [rsi + rax*4]
subss xmm0, xmm1
movss [rsi + rax*4], xmm0
add rdx, 4
dec ecx
jnz .pl
.nopen:
cmp dword [greedy], 0
je .topk
mov rcx, rsi
mov edx, [vocab]
call argmax_f32_avx2
jmp .out
.topk:
mov r13d, [top_k]
xor r14d, r14d
movss xmm2, [f_neg_inf]
xor ebx, ebx
mov r15d, [vocab]
lea rdi, [cand_val]
lea rbp, [cand_id]
.scan:
movss xmm0, [rsi + rbx*4]
comiss xmm0, xmm2
jbe .nx
cmp r14d, r13d
jb .grow
mov ecx, r13d
dec ecx
jmp .shift
.grow:
mov ecx, r14d
inc r14d
.shift:
test ecx, ecx
jz .place
movss xmm1, [rdi + rcx*4 - 4]
comiss xmm1, xmm0
jae .place
movss [rdi + rcx*4], xmm1
mov eax, [rbp + rcx*4 - 4]
mov [rbp + rcx*4], eax
dec ecx
jmp .shift
.place:
movss [rdi + rcx*4], xmm0
mov [rbp + rcx*4], ebx
cmp r14d, r13d
jb .nx
movss xmm2, [rdi + r13*4 - 4]
.nx:
inc ebx
cmp ebx, r15d
jb .scan
; ---- z = (v - vmax) / T, padded with -100 to a multiple of 8 ----------------------
movss xmm3, [cand_val]
movss xmm4, [inv_temp]
lea rdi, [probs]
lea rax, [cand_val]
xor ecx, ecx
.zl:
cmp ecx, 64
jae .zdone
cmp ecx, r14d
jae .pad
movss xmm0, [rax + rcx*4]
subss xmm0, xmm3
mulss xmm0, xmm4
movss [rdi + rcx*4], xmm0
inc ecx
jmp .zl
.pad:
mov dword [rdi + rcx*4], 0xC2C80000 ; -100.0f
inc ecx
jmp .zl
.zdone:
xor ebx, ebx
mov eax, r14d
add eax, 7
shr eax, 3
mov r15d, eax ; number of 8-float blocks
.expl:
vmovups ymm0, [rdi + rbx*4]
call exp_ymm0_avx2
vmovups [rdi + rbx*4], ymm0
add ebx, 8
dec r15d
jnz .expl
vzeroupper
; sum + normalise
xorps xmm5, xmm5
xor ecx, ecx
.suml:
addss xmm5, [rdi + rcx*4]
inc ecx
cmp ecx, r14d
jb .suml
xor ecx, ecx
.norml:
movss xmm0, [rdi + rcx*4]
divss xmm0, xmm5
movss [rdi + rcx*4], xmm0
inc ecx
cmp ecx, r14d
jb .norml
; top-p cut
xorps xmm5, xmm5 ; cum
xor ecx, ecx
.cutl:
addss xmm5, [rdi + rcx*4]
inc ecx
comiss xmm5, [top_p]
jae .cut_done
cmp ecx, r14d
jb .cutl
.cut_done:
mov r15d, ecx ; m candidates kept, xmm5 = cumulative mass
; r = rand01 * mass
mov rax, [rng]
mov rcx, rax
shr rcx, 12
xor rax, rcx
mov rcx, rax
shl rcx, 25
xor rax, rcx
mov rcx, rax
shr rcx, 27
xor rax, rcx
mov [rng], rax
mov rcx, 0x2545F4914F6CDD1D
imul rax, rcx
shr rax, 40
cvtsi2ss xmm0, rax
mulss xmm0, [f_inv_2p24]
mulss xmm0, xmm5 ; r
xorps xmm1, xmm1 ; acc
xor ecx, ecx
.pick:
addss xmm1, [rdi + rcx*4]
comiss xmm1, xmm0
ja .picked
inc ecx
cmp ecx, r15d
jb .pick
mov ecx, r15d
dec ecx
.picked:
lea rax, [cand_id]
mov eax, [rax + rcx*4]
.out:
EPILOGUE

; =============================================================================
; Commands
; =============================================================================
; starts_with: RSI = text, RDI = literal (z) -> EAX = 1 if text begins with literal
starts_with:
.l:
mov al, [rdi]
test al, al
jz .yes
cmp al, [rsi]
jne .no
inc rsi
inc rdi
jmp .l
.yes:
mov eax, 1
ret
.no:
xor eax, eax
ret

; handle_command: line_buf begins with '/' -> EAX = 1 if the user asked to quit
handle_command:
PROLOGUE
lea rsi, [line_buf]
lea rdi, [c_quit]
call starts_with
test eax, eax
jnz .quit
lea rsi, [line_buf]
lea rdi, [c_clear]
call starts_with
test eax, eax
jz .n1
call state_reset
lea rsi, [s_cleared]
call puts
jmp .ok
.n1:
lea rsi, [line_buf]
lea rdi, [c_greedy]
call starts_with
test eax, eax
jz .n2
mov dword [greedy], 1
lea rsi, [s_greedy]
call puts
jmp .ok
.n2:
lea rsi, [line_buf]
lea rdi, [c_sample]
call starts_with
test eax, eax
jz .n3
mov dword [greedy], 0
lea rsi, [s_sample]
call puts
jmp .ok
.n3:
lea rsi, [line_buf]
lea rdi, [c_tok]
call starts_with
test eax, eax
jz .n4
; /tok <text>: raw pre-tokenizer + BPE ids (compare with `q35pack tokenize`)
xor r9d, r9d
lea rdx, [line_buf + 5]
.len:
cmp byte [rdx + r9], 0
je .lend
inc r9
jmp .len
.lend:
mov r8, r9
mov rcx, [model_base]
lea rdx, [line_buf + 5]
lea r9, [tmp_ids]
call pretok_encode
mov r12d, eax
xor ebx, ebx
.tl:
cmp ebx, r12d
jae .tdone
lea rax, [tmp_ids]
mov eax, [rax + rbx*4]
call print_u32
lea rsi, [s_space]
call puts
inc ebx
jmp .tl
.tdone:
lea rsi, [s_crlf]
call puts
jmp .ok
.n4:
lea rsi, [line_buf]
lea rdi, [c_say]
call starts_with
test eax, eax
jz .n5
; /say <id>: print the vocabulary string of one token id (decoder check)
xor ebx, ebx
lea rsi, [line_buf + 5]
.dec:
movzx eax, byte [rsi]
sub eax, '0'
cmp eax, 9
ja .dec_done
imul ebx, ebx, 10
add ebx, eax
inc rsi
jmp .dec
.dec_done:
mov ecx, ebx
call emit_token
lea rsi, [s_crlf]
call puts
jmp .ok
.n5:
lea rsi, [line_buf]
lea rdi, [c_probe]
call starts_with
test eax, eax
jz .n6
; /probe <id>: fresh state, one forward step on token <id>, print the 5 best logits
xor ebx, ebx
lea rsi, [line_buf + 7]
.pdec:
movzx eax, byte [rsi]
sub eax, '0'
cmp eax, 9
ja .pdec_done
imul ebx, ebx, 10
add ebx, eax
inc rsi
jmp .pdec
.pdec_done:
call state_reset
mov ecx, ebx
mov edx, 1
call fwd_step
call print_top5
call state_reset
jmp .ok
.n6:
lea rsi, [line_buf]
lea rdi, [c_top5]
call starts_with
test eax, eax
jz .n7
; /top5 <text>: chat-template prefill of <text>, then the 5 best next-token logits
; (same quantity that `q35pack ref` prints as "top-5 next tokens")
lea rsi, [line_buf + 6]
lea rdi, [line_buf]
xor ecx, ecx
.mv:
mov al, [rsi + rcx]
mov [rdi + rcx], al
inc ecx
test al, al
jnz .mv
dec ecx ; text length
mov r12d, ecx
call state_reset
mov ecx, r12d
call build_prompt
mov r15, [ids_ptr]
mov r13d, [n_ids]
dec r13d
xor r12d, r12d
.t5pf:
cmp r12d, r13d
jae .t5last
mov ecx, [r15 + r12*4]
xor edx, edx
call fwd_step
inc r12d
jmp .t5pf
.t5last:
mov ecx, [r15 + r13*4]
mov edx, 1
call fwd_step
call print_top5
call state_reset
jmp .ok
.n7:
lea rsi, [line_buf]
lea rdi, [c_font]
call starts_with
test eax, eax
jz .n8
; /font N : framebuffer console font scale 1..8 (clears the screen)
movzx ecx, byte [line_buf + 6]
sub ecx, '0'
cmp ecx, 1
jb .ok
cmp ecx, 8
ja .ok
cmp dword [gc_active], 0
je .ok
call gcon_set_scale
call print_grid
jmp .ok
.n8:
lea rsi, [line_buf]
lea rdi, [c_mode]
call starts_with
test eax, eax
jz .n9
; /mode      : list video modes     /mode N : switch to mode N (framebuffer console only)
cmp dword [gc_active], 0
je .ok
mov rbx, [gop_ptr]
mov rax, [rbx + 0x18]
mov r12d, [rax] ; MaxMode
mov r13d, [rax + 4] ; current mode
cmp byte [line_buf + 5], 0 ; bare /mode (bytes after the NUL are stale)
je .mode_list
movzx eax, byte [line_buf + 6]
sub eax, '0'
cmp eax, 9
ja .mode_list
xor r14d, r14d
lea rsi, [line_buf + 6]
.mdec:
movzx eax, byte [rsi]
sub eax, '0'
cmp eax, 9
ja .mdone
imul r14d, r14d, 10
add r14d, eax
inc rsi
jmp .mdec
.mdone:
cmp r14d, r12d
jae .ok
mov rcx, rbx
mov edx, r14d
lea r8, [gop_sz]
lea r9, [gop_info]
call [rbx]
test rax, rax
jnz .ok
mov rax, [gop_info]
cmp dword [rax + 0xC], 1
ja .ok
mov ecx, [rax + 4]
imul ecx, [rax + 8]
cmp ecx, 8294400
ja .ok
mov rcx, rbx
mov edx, r14d
call [rbx + 8] ; SetMode
call gcon_remode
call print_grid
jmp .ok
.mode_list:
xor r14d, r14d
.ml:
cmp r14d, r12d
jae .mlend
mov rcx, rbx
mov edx, r14d
lea r8, [gop_sz]
lea r9, [gop_info]
call [rbx]
test rax, rax
jnz .mnext
mov rax, [gop_info]
cmp dword [rax + 0xC], 1
ja .mnext
lea rsi, [s_mode_pre]
call puts
mov eax, r14d
call print_u32
lea rsi, [s_colon]
call puts
mov rax, [gop_info]
mov eax, [rax + 4]
call print_u32
lea rsi, [s_x]
call puts
mov rax, [gop_info]
mov eax, [rax + 8]
call print_u32
cmp r14d, r13d
jne .mnl
lea rsi, [s_cur]
call puts
.mnl:
lea rsi, [s_crlf]
call puts
.mnext:
inc r14d
jmp .ml
.mlend:
lea rsi, [s_crlf]
call puts
jmp .ok
.n9:
lea rsi, [line_buf]
lea rdi, [c_ip]
call starts_with
test eax, eax
jz .n10
cmp byte [line_buf + 3], ' '
jne .ip_show
lea rsi, [line_buf + 4]
call net_parse_ip
test eax, eax
jz .ip_show
mov [net_local_ip], eax
.ip_show:
call net_print_status
jmp .ok
.n10:
lea rsi, [line_buf]
lea rdi, [c_system]
call starts_with
test eax, eax
jz .n11
cmp byte [line_buf + 7], ' '
jne .sys_show
lea rsi, [line_buf + 8]
lea rdi, [c_off]
call starts_with
test eax, eax
jnz .sys_off
lea rsi, [line_buf + 8]
xor ecx, ecx
.sl:
cmp byte [rsi + rcx], 0
je .sl_end
inc ecx
jmp .sl
.sl_end:
test ecx, ecx
jz .sys_show
cmp ecx, SYS_MAX
jbe .sl_ok
mov ecx, SYS_MAX
.sl_ok:
mov [sys_len], ecx
lea rdi, [sys_buf]
rep movsb
mov byte [rdi], 0
call state_reset
lea rsi, [s_sys_set]
call puts
jmp .ok
.sys_off:
mov dword [sys_len], 0
mov byte [sys_buf], 0
call state_reset
lea rsi, [s_sys_off]
call puts
jmp .ok
.sys_show:
cmp dword [sys_len], 0
jne .sys_text
lea rsi, [s_sys_none]
call puts
jmp .ok
.sys_text:
lea rsi, [sys_buf]
call puts
lea rsi, [s_crlf]
call puts
jmp .ok
.n11:
lea rsi, [line_buf]
lea rdi, [c_max]
call starts_with
test eax, eax
jz .n12
cmp byte [line_buf + 4], ' '
jne .max_show
xor ecx, ecx
lea rsi, [line_buf + 5]
.mxd:
movzx eax, byte [rsi]
sub eax, '0'
cmp eax, 9
ja .mx_done
imul ecx, ecx, 10
add ecx, eax
cmp ecx, 100000
ja .max_show
inc rsi
jmp .mxd
.mx_done:
cmp ecx, 16
jb .max_show
cmp ecx, 4096
jbe .mx_ok
mov ecx, 4096
.mx_ok:
mov [max_new], ecx
.max_show:
lea rsi, [s_max_a]
call puts
mov eax, [max_new]
call print_u32
lea rsi, [s_max_b]
call puts
jmp .ok
.n12:
lea rsi, [s_help]
call puts
.ok:
xor eax, eax
EPILOGUE
.quit:
mov eax, 1
EPILOGUE

; print_top5: prints the five best logits (destroys them)
print_top5:
PROLOGUE
mov r12d, 5
.prow:
mov rax, [arena_base]
mov rcx, [rax + RT_LOGITS]
mov edx, [vocab]
call argmax_f32_avx2
mov r13d, eax
lea rsi, [s_pid]
call puts
mov eax, r13d
call print_u32
lea rsi, [s_plogit]
call puts
mov rax, [arena_base]
mov rax, [rax + RT_LOGITS]
movss xmm0, [rax + r13*4]
mulss xmm0, [f_1000]
cvtss2si eax, xmm0
call print_milli
lea rsi, [s_crlf]
call puts
mov rax, [arena_base]
mov rax, [rax + RT_LOGITS]
mov dword [rax + r13*4], 0xFF800000
dec r12d
jnz .prow
EPILOGUE

; -----------------------------------------------------------------------------
; set_best_mode: pick the largest GOP video mode <= MODE_MAX_W x MODE_MAX_H, then the
; largest console text mode the firmware offers for it. Best effort, never fatal.
; Build with -DNO_MODESET to keep the firmware default.
; -----------------------------------------------------------------------------
%define MODE_MAX_W 1920
%define MODE_MAX_H 1080
set_best_mode:
PROLOGUE
lea rcx, [guid_gop]
xor edx, edx
lea r8, [gop_ptr]
BSCALL BS_LOCATE_PROTOCOL
test rax, rax
jnz .text_modes
mov rbx, [gop_ptr]
mov dword [bw_area], 0
mov dword [bw_idx], -1
mov rax, [rbx + 0x18]
mov r12d, [rax] ; MaxMode
xor r13d, r13d
mov r14d, -1
xor r15d, r15d
.gl:
cmp r13d, r12d
jae .gdone
mov rcx, rbx
mov edx, r13d
lea r8, [gop_sz]
lea r9, [gop_info]
call [rbx]
test rax, rax
jnz .gnext
mov rax, [gop_info]
mov ecx, [rax + 4]
mov edx, [rax + 8]
cmp dword [rax + 0xC], 3 ; BltOnly: no framebuffer
je .gnext
cmp ecx, MODE_MAX_W
ja .gnext
cmp edx, MODE_MAX_H
ja .gnext
mov eax, ecx
imul eax, edx
mov r8d, ecx ; widescreen (w/h >= 1.4)? remember the largest such mode
imul r8d, 10
mov r9d, edx
imul r9d, 14
cmp r8d, r9d
jb .not_wide
cmp eax, [bw_area]
jbe .not_wide
mov [bw_area], eax
mov [bw_idx], r13d
.not_wide:
cmp eax, r15d
jbe .gnext
mov r15d, eax
mov r14d, r13d
.gnext:
inc r13d
jmp .gl
.gdone:
mov eax, [bw_idx] ; prefer the widescreen mode when one exists
cmp eax, -1
je .no_wide
mov r14d, eax
.no_wide:
cmp r14d, -1
je .text_modes
mov rcx, rbx
mov edx, r14d
call [rbx + 8] ; SetMode
.text_modes:
mov rbx, [conout]
mov rax, [rbx + 0x48] ; ConOut->Mode
mov r12d, [rax] ; MaxMode
xor r13d, r13d
mov r14d, -1
xor r15d, r15d
.tl:
cmp r13d, r12d
jae .tdone
mov rcx, rbx
mov edx, r13d
lea r8, [tx_cols]
lea r9, [tx_rows]
call [rbx + 0x18] ; QueryMode
test rax, rax
jnz .tnext
mov rax, [tx_cols]
imul rax, [tx_rows]
cmp rax, r15
jbe .tnext
mov r15, rax
mov r14d, r13d
.tnext:
inc r13d
jmp .tl
.tdone:
cmp r14d, -1
je .done
mov rcx, rbx
mov edx, r14d
call [rbx + 0x20] ; SetMode
.done:
EPILOGUE

; print_grid: show the active text grid size, e.g. "Console: 180x52"
print_grid:
PROLOGUE
cmp dword [gc_active], 0
je .firm
lea rsi, [s_grid]
call puts
mov eax, [gc_cols]
call print_u32
lea rsi, [s_x]
call puts
mov eax, [gc_rows]
call print_u32
lea rsi, [s_gfont]
call puts
mov eax, [gc_s]
call print_u32
lea rsi, [s_rparen]
call puts
jmp .d
.firm:
mov rbx, [conout]
mov rax, [rbx + 0x48]
mov edx, [rax + 4]
mov rcx, rbx
lea r8, [tx_cols]
lea r9, [tx_rows]
call [rbx + 0x18]
test rax, rax
jnz .d
lea rsi, [s_grid]
call puts
mov eax, [tx_cols]
call print_u32
lea rsi, [s_x]
call puts
mov eax, [tx_rows]
call print_u32
lea rsi, [s_crlf]
call puts
.d:
EPILOGUE
