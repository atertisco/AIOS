; =============================================================================
; bpe.asm — Pure x86-64 NASM BPE Encoder & Decoder for Qwen 3.5 (.asmbin)
; Requires: asmbin_fmt.inc (BITS 64, DEFAULT REL, Microsoft x64 ABI)
; =============================================================================
; -----------------------------------------------------------------------------
; bpe_decode_token: O(1) Token ID -> UTF-8 string slice
; IN: RCX = asmbin_base
; EDX = token_id (uint32_t)
; OUT: RAX = pointer to UTF-8 bytes in .asmbin (0 if out of range)
; EDX = byte length (uint32_t)
; R8D = flags (bit 0 = special control token; skip printing)
; -----------------------------------------------------------------------------
bpe_decode_token:
cmp edx, [rcx + HDR_VOCAB_SIZE]
jae .invalid
mov r9, [rcx + HDR_OFF_VOCAB_ENTRIES]
add r9, rcx ; r9 = VocabEntry[0]
mov eax, edx ; zero-extend token_id
lea r9, [r9 + rax*8] ; r9 = &VocabEntry[token_id]
mov eax, [r9 + 0] ; str_offset (zero-extended)
add rax, [rcx + HDR_OFF_VOCAB_STRINGS]
add rax, rcx ; RAX = pointer to UTF-8 bytes
movzx edx, word [r9 + 4] ; EDX = str_len
movzx r8d, word [r9 + 6] ; R8D = flags
ret
.invalid:
xor eax, eax
xor edx, edx
xor r8d, r8d
ret
; -----------------------------------------------------------------------------
; bpe_encode: UTF-8 byte slice -> BPE Token ID array (in-place greedy merges)
; IN: RCX = asmbin_base
; RDX = utf8_in_ptr (const uint8_t*)
; R8 = utf8_len (size_t, bytes)
; R9 = out_tokens (uint32_t*, capacity >= utf8_len)
; OUT: RAX = num_tokens (size_t)
; -----------------------------------------------------------------------------
bpe_encode:
test r8, r8
jz .empty_in
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
; --- Pass 1: Map raw UTF-8 bytes -> initial single-byte token IDs --------
mov r10, [rcx + HDR_OFF_BPE_BYTE_MAP]
add r10, rcx ; r10 = uint32_t byte_to_token[256]
xor rax, rax
.byte_loop:
movzx r11d, byte [rdx + rax]
mov r11d, [r10 + r11*4]
mov [r9 + rax*4], r11d
inc rax
cmp rax, r8
jb .byte_loop
mov rdi, r9 ; RDI = out_tokens
mov rsi, r8 ; RSI = n (current token count)
cmp rsi, 2
jb .done
; --- Setup hash table parameters in persistent registers -----------------
mov r12, [rcx + HDR_OFF_BPE_HASH]
add r12, rcx ; R12 = BpeMergeSlot[0]
mov ecx, [rcx + HDR_BPE_HASH_BITS] ; CL = hash_bits (e.g. 19)
mov r13d, 1
shl r13, cl
dec r13 ; R13 = hash_mask ((1 << bits) - 1)
mov r14d, 64
sub r14d, ecx ; R14B = shift (64 - bits)
mov r15, BPE_HASH_MULT ; R15 = 0x9E3779B97F4A7C15
; --- Pass 2: Find lowest-rank adjacent pair & compact all occurrences ----
.merge_loop:
mov ebx, 0xFFFFFFFF ; EBX = best_rank (sentinel = none)
xor r11d, r11d ; R11D = best_merged_id
xor ebp, ebp ; RBP = best_key (a | (b << 32))
xor r8, r8 ; R8 = scan index i
lea r9, [rsi - 1] ; R9 = n - 1
.scan_loop:
mov rax, [rdi + r8*4] ; Load (tokens[i] | tokens[i+1] << 32)
mov rdx, rax
imul rdx, r15 ; Fibonacci 64-bit hash
mov cl, r14b
shr rdx, cl ; slot_idx = hash >> (64 - bits)
.probe_loop:
mov r10, rdx
shl r10, 4 ; * sizeof(BpeMergeSlot) (16 bytes)
add r10, r12
mov rcx, [r10 + BPE_SLOT_KEY]
cmp rcx, rax
je .probe_hit
cmp rcx, -1 ; BPE_EMPTY_KEY -> pair cannot merge
je .probe_miss
inc rdx
and rdx, r13 ; Linear probe wrap-around
jmp .probe_loop
.probe_hit:
mov edx, [r10 + BPE_SLOT_RANK]
cmp edx, ebx
jae .probe_miss ; Keep strictly lower rank
mov ebx, edx ; best_rank = slot.rank
mov rbp, rax ; best_key = key
mov r11d, [r10 + BPE_SLOT_MERGED_ID]
.probe_miss:
inc r8
cmp r8, r9
jb .scan_loop
cmp ebx, 0xFFFFFFFF ; No mergeable pairs left?
je .done
; --- Compact all non-overlapping occurrences of best_key (RBP) -----------
xor r8, r8 ; R8 = read index
xor r9, r9 ; R9 = write index
lea r10, [rsi - 1] ; R10 = n - 1
.compact_loop:
cmp r8, rsi
jae .compact_done
cmp r8, r10 ; At least 2 tokens remaining?
jae .copy_single
mov rax, [rdi + r8*4]
cmp rax, rbp
jne .copy_single
mov [rdi + r9*4], r11d ; Write merged_id
inc r9
add r8, 2 ; Advance past both merged tokens
jmp .compact_loop
.copy_single:
mov eax, [rdi + r8*4]
mov [rdi + r9*4], eax
inc r9
inc r8
jmp .compact_loop
.compact_done:
mov rsi, r9 ; n = new token count
cmp rsi, 2
jae .merge_loop
.done:
mov rax, rsi ; Return num_tokens
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
.empty_in:
xor eax, eax
ret
