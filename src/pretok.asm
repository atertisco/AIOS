; =============================================================================
; pretok.asm - Qwen-style regex pre-tokenizer + BPE driver (ASCII-exact)
; Requires: bpe.asm (bpe_encode). Microsoft x64 ABI.
;
; Implements the standard GPT-4/Qwen split pattern by hand:
;   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
;   | ' '?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
; Character classes: ASCII is exact. Every byte >= 0x80 is treated as a LETTER
; (so accented letters / CJK behave correctly; non-ASCII punctuation such as
; U+2014 is approximated as a letter).
; -----------------------------------------------------------------------------
; pretok_encode: RCX = asmbin_base, RDX = utf8 ptr, R8 = len, R9 = out uint32[>=len]
;   OUT: RAX = number of tokens written
; -----------------------------------------------------------------------------
pretok_encode:
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 0x28
mov r12, rcx
mov r13, rdx
mov r14, r8
mov r15, r9
xor ebx, ebx
.loop:
test r14, r14
jz .done
mov rcx, r13
mov rdx, r14
call pretok_next_len
mov ebp, eax
mov rcx, r12
mov rdx, r13
mov r8, rbp
lea r9, [r15 + rbx*4]
call bpe_encode
add rbx, rax
add r13, rbp
sub r14, rbp
jmp .loop
.done:
mov rax, rbx
add rsp, 0x28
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
; pretok_next_len: RCX = ptr, RDX = remaining (>= 1) -> EAX = length of next piece (>= 1)
; Leaf; clobbers RAX, RCX(no), R8-R11.
; class table: 1 letter, 2 digit, 4 CR/LF, 8 other whitespace, 0 other
; -----------------------------------------------------------------------------
pretok_next_len:
lea r8, [pt_cls]
movzx eax, byte [rcx]
movzx r9d, byte [r8 + rax]
cmp al, 0x27
jne .alt2
cmp rdx, 2
jb .alt2
movzx r10d, byte [rcx + 1]
or r10d, 0x20
cmp r10b, 's'
je .ret2
cmp r10b, 't'
je .ret2
cmp r10b, 'm'
je .ret2
cmp r10b, 'd'
je .ret2
cmp rdx, 3
jb .alt2
movzx r11d, byte [rcx + 2]
or r11d, 0x20
cmp r10b, 'r'
je .chk_e
cmp r10b, 'v'
je .chk_e
cmp r10b, 'l'
jne .alt2
cmp r11b, 'l'
je .ret3
jmp .alt2
.chk_e:
cmp r11b, 'e'
je .ret3
jmp .alt2
.ret2:
mov eax, 2
ret
.ret3:
mov eax, 3
ret
.alt2:
cmp r9d, 1
jne .alt2b
mov r10d, 1
jmp .scan_letters
.alt2b:
test r9d, 6
jnz .alt3
cmp rdx, 2
jb .alt3
movzx r11d, byte [rcx + 1]
cmp byte [r8 + r11], 1
jne .alt3
mov r10d, 2
.scan_letters:
cmp r10, rdx
jae .ret_r10
movzx r11d, byte [rcx + r10]
cmp byte [r8 + r11], 1
jne .ret_r10
inc r10
jmp .scan_letters
.ret_r10:
mov eax, r10d
ret
.alt3:
cmp r9d, 2
jne .alt4
mov eax, 1
ret
.alt4:
xor r10d, r10d
test r9d, r9d
jz .a4_scan
cmp al, 0x20
jne .alt5
cmp rdx, 2
jb .alt5
movzx r11d, byte [rcx + 1]
cmp byte [r8 + r11], 0
jne .alt5
mov r10d, 1
.a4_scan:
cmp r10, rdx
jae .a4_nl
movzx r11d, byte [rcx + r10]
cmp byte [r8 + r11], 0
jne .a4_nl
inc r10
jmp .a4_scan
.a4_nl:
cmp r10, rdx
jae .ret_r10
movzx r11d, byte [rcx + r10]
cmp byte [r8 + r11], 4
jne .ret_r10
inc r10
jmp .a4_nl
.alt5:
xor r10d, r10d
xor r9d, r9d
.ws_scan:
cmp r10, rdx
jae .ws_end
movzx eax, byte [rcx + r10]
movzx eax, byte [r8 + rax]
cmp eax, 4
je .ws_nl
cmp eax, 8
jne .ws_end
inc r10
jmp .ws_scan
.ws_nl:
inc r10
mov r9d, r10d
jmp .ws_scan
.ws_end:
test r9d, r9d
jz .ws_nonl
mov eax, r9d
ret
.ws_nonl:
cmp r10, rdx
je .ret_r10
cmp r10, 2
jb .ret_r10
dec r10
mov eax, r10d
ret
align 16
pt_cls:
%assign i 0
%rep 256
%if (i >= 'A' && i <= 'Z') || (i >= 'a' && i <= 'z') || i >= 0x80
db 1
%elif i >= '0' && i <= '9'
db 2
%elif i == 10 || i == 13
db 4
%elif i == 32 || i == 9 || i == 11 || i == 12
db 8
%else
db 0
%endif
%assign i i+1
%endrep
