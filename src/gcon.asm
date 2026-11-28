; =============================================================================
; gcon.asm - framebuffer text console (GOP, 32 bpp) with integer-scaled 8x16 font.
; All drawing goes to a shadow buffer in RAM; touched rectangles are then copied to the
; framebuffer (write-only, no slow reads of video memory). Falls back to the firmware
; console when no usable GOP mode exists (gc_active stays 0).
; Colors are neutral grays so RGB and BGR pixel formats need no handling.
; =============================================================================
%define GC_FG 0x00E6E6E6
%define GC_BG 0x00101214
%define HIST_ROWS 4096 ; scrollback ring: 4096 text rows x 512 cells x 4 bytes = 8 MiB
%define GC_SHADOW_BYTES 33554432 ; 3840x2160x4 plus margin; larger modes are refused

; gcon_load_mode: read the current GOP mode into gc_* (EAX = 0 ok, 1 unusable)
gcon_load_mode:
cmp qword [gop_ptr], 0
je .no
mov rax, [gop_ptr]
mov rax, [rax + 0x18] ; Mode
mov rcx, [rax + 0x18] ; FrameBufferBase
mov [gc_fb], rcx
mov rdx, [rax + 8] ; Info
cmp dword [rdx + 0xC], 1 ; PixelFormat: 0 = RGB, 1 = BGR; others unsupported
ja .no
mov ecx, [rdx + 0x20]
shl ecx, 2
mov eax, [rdx + 8]
imul rax, rcx
cmp rax, GC_SHADOW_BYTES
ja .no
mov [gc_stride], ecx
shr ecx, 2
mov [gc_ppsl], ecx
mov ecx, [rdx + 4]
mov [gc_w], ecx
mov ecx, [rdx + 8]
mov [gc_h], ecx
xor eax, eax
ret
.no:
mov eax, 1
ret

; gcon_auto_scale: ECX = font scale chosen from the current width (1..4)
gcon_auto_scale:
mov eax, [gc_w]
xor edx, edx
mov ecx, 960
div ecx
test eax, eax
jnz .s1
mov eax, 1
.s1:
cmp eax, 4
jbe .s2
mov eax, 4
.s2:
mov ecx, eax
ret

gcon_init:
PROLOGUE
call gcon_load_mode
test eax, eax
jnz .no
cmp qword [gc_sh], 0
jne .have
mov r8d, GC_SHADOW_BYTES / 4096
xor ecx, ecx
mov edx, 2
lea r9, [gc_sh]
BSCALL BS_ALLOCATE_PAGES
test rax, rax
jnz .no
.have:
cmp qword [gc_hist], 0
jne .have2
mov r8d, (HIST_ROWS * 2048) / 4096
xor ecx, ecx
mov edx, 2
lea r9, [gc_hist]
BSCALL BS_ALLOCATE_PAGES
test rax, rax
jnz .no
.have2:
call gcon_auto_scale
mov dword [gc_active], 1
call gcon_set_scale
xor eax, eax
EPILOGUE
.no:
mov eax, 1
EPILOGUE

; gcon_remode: the GOP mode was changed; reload geometry, pick a scale, clear
gcon_remode:
PROLOGUE
call gcon_load_mode
test eax, eax
jnz .d
call gcon_auto_scale
call gcon_set_scale
xor eax, eax
.d:
EPILOGUE

; gcon_set_scale: ECX = integer font scale (1..8); recomputes the grid and clears the screen
gcon_set_scale:
PROLOGUE
mov [gc_s], ecx
mov eax, ecx
shl eax, 3
mov [gc_cw], eax
mov eax, ecx
shl eax, 4
mov [gc_ch], eax
mov eax, [gc_w]
xor edx, edx
div dword [gc_cw]
cmp eax, 512 ; history rows hold 512 cells
jbe .cc
mov eax, 512
.cc:
mov [gc_cols], eax
imul eax, [gc_cw]
mov edx, [gc_w]
sub edx, eax
shr edx, 1
mov [gc_mx], edx
mov eax, [gc_h]
xor edx, edx
div dword [gc_ch]
mov [gc_rows], eax
imul eax, [gc_ch]
mov edx, [gc_h]
sub edx, eax
shr edx, 1
mov [gc_my], edx
call gcon_clear
EPILOGUE

gcon_clear:
PROLOGUE
mov rdi, [gc_sh]
mov eax, [gc_ppsl]
mov ecx, [gc_h]
imul rax, rcx
mov rcx, rax
mov eax, GC_BG
rep stosd
mov dword [gc_col], 0
mov dword [gc_row], 0
mov dword [gc_base], 0
mov dword [gc_view], 0
mov rdi, [gc_hist]
test rdi, rdi
jz .nh
mov ecx, 512
xor eax, eax
rep stosd
.nh:
xor ecx, ecx
xor edx, edx
mov r8d, [gc_w]
mov r9d, [gc_h]
call gcon_blit
EPILOGUE

; gcon_blit: copy rectangle ECX=x EDX=y R8D=w R9D=h (pixels) from the shadow buffer to the framebuffer
gcon_blit:
PROLOGUE
mov r10d, [gc_stride]
mov eax, edx
imul rax, r10
mov r11d, ecx
shl r11, 2
add rax, r11
mov rsi, [gc_sh]
add rsi, rax
mov rdi, [gc_fb]
add rdi, rax
mov r12d, r9d
.row:
mov r13, rsi
mov r14, rdi
mov ecx, r8d
rep movsd
mov rsi, r13
mov rdi, r14
add rsi, r10
add rdi, r10
dec r12d
jnz .row
EPILOGUE

; gcon_glyph: EAX = code point -> RAX = pointer to its 16 glyph rows (fallback glyph if unknown)
gcon_glyph:
lea r8, [gc_ranges]
xor r9d, r9d
cmp eax, 0xFFFF
jbe .l
mov eax, 0xFFFF
.l:
movzx edx, word [r8]
movzx ecx, word [r8 + 2]
test ecx, ecx
jz .fb
mov r10d, eax
sub r10d, edx
jb .next
cmp r10d, ecx
jb .found
.next:
add r9d, ecx
add r8, 4
jmp .l
.found:
add r10d, r9d
shl r10d, 4
lea rax, [gc_font]
add rax, r10
ret
.fb:
shl r9d, 4
lea rax, [gc_font]
add rax, r9
ret

; gcon_draw: EAX = code point, drawn at the cursor cell (no cursor movement)
gcon_draw:
PROLOGUE
call gcon_glyph
mov r12, rax
mov eax, [gc_col]
imul eax, [gc_cw]
add eax, [gc_mx]
mov r13d, eax
mov eax, [gc_row]
imul eax, [gc_ch]
add eax, [gc_my]
mov r14d, eax
mov r15d, [gc_s]
mov ebx, [gc_stride]
mov eax, r14d
imul rax, rbx
mov ecx, r13d
shl rcx, 2
add rax, rcx
add rax, [gc_sh]
mov rdi, rax
xor ebp, ebp
.gy:
movzx esi, byte [r12 + rbp]
mov r8d, r15d
.sy:
mov r9, rdi
mov edx, 0x80
.gx:
mov eax, GC_BG
test esi, edx
jz .px
mov eax, GC_FG
.px:
mov ecx, r15d
.sx:
mov [r9], eax
add r9, 4
dec ecx
jnz .sx
shr edx, 1
jnz .gx
add rdi, rbx
dec r8d
jnz .sy
inc ebp
cmp ebp, 16
jb .gy
mov ecx, r13d
mov edx, r14d
mov r8d, [gc_cw]
mov r9d, [gc_ch]
call gcon_blit
EPILOGUE

gcon_scroll:
PROLOGUE
inc dword [gc_base]
mov ebx, [gc_stride]
mov eax, [gc_my]
imul rax, rbx
add rax, [gc_sh]
mov rdi, rax
mov eax, [gc_ch]
imul rax, rbx
lea rsi, [rdi + rax]
mov eax, [gc_rows]
dec eax
imul eax, [gc_ch]
mov ecx, [gc_ppsl]
imul rax, rcx
mov rcx, rax
rep movsd
mov eax, [gc_ch]
mov ecx, [gc_ppsl]
imul rax, rcx
mov rcx, rax
mov eax, GC_BG
rep stosd
xor ecx, ecx
mov edx, [gc_my]
mov r8d, [gc_w]
mov eax, [gc_rows]
imul eax, [gc_ch]
mov r9d, eax
call gcon_blit
EPILOGUE

gcon_newline:
PROLOGUE
mov dword [gc_col], 0
mov eax, [gc_row]
inc eax
cmp eax, [gc_rows]
jb .ok
call gcon_scroll
mov eax, [gc_rows]
dec eax
.ok:
mov [gc_row], eax
mov rdi, [gc_hist]
test rdi, rdi
jz .z
mov ecx, [gc_base]
add ecx, eax
and ecx, HIST_ROWS - 1
shl rcx, 11
add rdi, rcx
mov ecx, 512
xor eax, eax
rep stosd
.z:
EPILOGUE

; gcon_putcp: EAX = Unicode code point (control codes: CR, LF, BS, TAB handled)
gcon_putcp:
PROLOGUE
mov ebx, eax
cmp dword [gc_view], 0
je .nv
call gcon_snap
.nv:
cmp ebx, 13
je .cr
cmp ebx, 10
je .nl
cmp ebx, 8
je .bs
cmp ebx, 9
je .tab
cmp ebx, 0x20
jb .done
cmp ebx, 0x7F
je .done
cmp ebx, 0xD800
jb .draw
cmp ebx, 0xE000
jae .draw
mov ebx, 0xFFFD
.draw:
mov eax, [gc_col]
cmp eax, [gc_cols]
jb .d1
call gcon_newline
.d1:
mov rax, [gc_hist]
test rax, rax
jz .nh2
mov ecx, [gc_base]
add ecx, [gc_row]
and ecx, HIST_ROWS - 1
shl rcx, 11
add rax, rcx
mov ecx, [gc_col]
mov [rax + rcx*4], ebx
.nh2:
mov eax, ebx
call gcon_draw
inc dword [gc_col]
jmp .done
.cr:
mov dword [gc_col], 0
jmp .done
.nl:
call gcon_newline
jmp .done
.bs:
cmp dword [gc_col], 0
je .done
dec dword [gc_col]
jmp .done
.tab:
mov eax, [gc_col]
and eax, 3
mov r12d, 4
sub r12d, eax
.tl:
mov eax, 0x20
call gcon_putcp
dec r12d
jnz .tl
.done:
EPILOGUE

; gcon_cursor: ECX = 1 draw block cursor (framebuffer only), 0 erase it (restore from shadow)
gcon_cursor:
PROLOGUE
cmp dword [gc_active], 0
je .d
cmp dword [gc_view], 0
jne .d
mov eax, [gc_col]
cmp eax, [gc_cols]
jb .c1
mov eax, [gc_cols]
dec eax
.c1:
imul eax, [gc_cw]
add eax, [gc_mx]
mov r13d, eax
mov eax, [gc_row]
imul eax, [gc_ch]
add eax, [gc_my]
mov r14d, eax
test ecx, ecx
jz .off
mov eax, r14d
mov ebx, [gc_stride]
imul rax, rbx
mov edx, r13d
shl rdx, 2
add rax, rdx
add rax, [gc_fb]
mov rdi, rax
mov r12d, [gc_ch]
.rl:
mov rdx, rdi
mov ecx, [gc_cw]
mov eax, GC_FG
rep stosd
mov rdi, rdx
add rdi, rbx
dec r12d
jnz .rl
jmp .d
.off:
mov ecx, r13d
mov edx, r14d
mov r8d, [gc_cw]
mov r9d, [gc_ch]
call gcon_blit
.d:
EPILOGUE

; gcon_redraw: repaint the whole grid from the history ring at the current gc_view offset
gcon_redraw:
PROLOGUE
cmp qword [gc_hist], 0
je .d
mov r14d, [gc_col]
mov r15d, [gc_row]
mov ebp, [gc_base]
add ebp, r15d ; ebp = absolute line of the cursor row (nothing exists below it)
mov r13d, [gc_base]
sub r13d, [gc_view] ; absolute line shown on the top screen row
xor r12d, r12d
.r:
cmp r12d, [gc_rows]
jae .end
mov [gc_row], r12d
lea esi, [r13 + r12]
xor edi, edi
test esi, esi
js .rs
cmp esi, ebp
jg .rs
mov edi, esi
and edi, HIST_ROWS - 1
shl rdi, 11
add rdi, [gc_hist]
.rs:
xor ebx, ebx
.c:
cmp ebx, [gc_cols]
jae .nr
mov [gc_col], ebx
mov eax, 0x20
test rdi, rdi
jz .g
mov eax, [rdi + rbx*4]
test eax, eax
jnz .g
mov eax, 0x20
.g:
call gcon_draw
inc ebx
jmp .c
.nr:
inc r12d
jmp .r
.end:
mov [gc_col], r14d
mov [gc_row], r15d
.d:
EPILOGUE

gcon_snap: ; back to the live screen
PROLOGUE
mov dword [gc_view], 0
call gcon_redraw
EPILOGUE

; gcon_view_delta: ECX = signed number of lines to move back into history (negative = forward)
gcon_view_delta:
PROLOGUE
cmp dword [gc_active], 0
je .d
mov eax, [gc_view]
add eax, ecx
jns .p
xor eax, eax
.p:
mov edx, [gc_base]
mov ecx, HIST_ROWS
sub ecx, [gc_rows]
cmp edx, ecx
jbe .m
mov edx, ecx
.m:
cmp eax, edx
jbe .s
mov eax, edx
.s:
cmp eax, [gc_view]
je .d
mov [gc_view], eax
call gcon_redraw
.d:
EPILOGUE

%include "font8x16.inc"
