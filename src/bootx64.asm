; =============================================================================
; bootx64.asm - AIOS: Qwen3.5-0.8B bare-metal UEFI application (PE32+ image)
;
;   nasm -f bin -I . bootx64.asm -o BOOTX64.EFI            (single-core)
;   nasm -f bin -I . -DUSE_MP bootx64.asm -o BOOTX64.EFI   (+ multi-core workers)
;
; No linker, no C, no EDK2.  100% RIP-relative, so the firmware may load it at
; any address without relocations.  Sections: .text (R+X: code + constants),
; .data (R+W: variables, buffers, strings).  File offset == RVA.
; =============================================================================
BITS 64
DEFAULT REL
%include "uefi.inc"
%include "macros.inc"

section .hdr start=0
dos_hdr:
db 'M', 'Z'
times 58 db 0
dd pe_hdr
pe_hdr:
db 'P', 'E', 0, 0
dw 0x8664 ; Machine x86-64
dw 2 ; NumberOfSections
dd 0, 0, 0
dw opt_hdr_end - opt_hdr
dw 0x0022 ; EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
opt_hdr:
dw 0x020B ; PE32+
db 0, 0
dd (text_end - text_start) ; SizeOfCode
dd (data_end - data_start) ; SizeOfInitializedData
dd 0
dd efi_main ; AddressOfEntryPoint (RVA)
dd text_start ; BaseOfCode
dq 0x0000000000400000
dd 0x1000 ; SectionAlignment
dd 0x1000 ; FileAlignment
dw 0, 0, 0, 0, 0, 0
dd 0
dd data_start + (data_end - data_start) ; SizeOfImage
dd 0x1000 ; SizeOfHeaders
dd 0
dw 10 ; Subsystem: EFI_APPLICATION
dw 0x0100 ; NX_COMPAT
dq 0x100000, 0x100000 ; stack reserve/commit
dq 0x100000, 0x100000 ; heap reserve/commit
dd 0
dd 16
times 16 dq 0
opt_hdr_end:
db ".text", 0, 0, 0
dd (text_end - text_start)
dd text_start
dd (text_end - text_start)
dd text_start
dd 0, 0
dw 0, 0
dd 0x60000020
db ".data", 0, 0, 0
dd (data_end - data_start)
dd data_start
dd (data_end - data_start)
dd data_start
dd 0, 0
dw 0, 0
dd 0xC0000040
times 0x1000 - ($ - $$) db 0

section .text follows=.hdr align=4096
text_start:
section .data follows=.text align=4096
data_start:
section .text
%include "core.inc"
%include "bpe.asm"
%include "pretok.asm"
%include "main.asm"
%include "gcon.asm"
%include "net.asm"
section .data
%include "appdata.inc"
section .data
align 4096, db 0
data_end:
section .text
align 4096, db 0
text_end:
