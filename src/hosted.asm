; hosted.asm - assemble the application as an ELF object for native testing against a mock UEFI
BITS 64
DEFAULT REL
%define HOSTED
%include "uefi.inc"
%include "macros.inc"
%include "core.inc"
section .text
%include "bpe.asm"
%include "pretok.asm"
%include "main.asm"
%include "gcon.asm"
%include "net.asm"
%include "appdata.inc"
global efi_main, n_ids, pos, arena_base, gen_count, model_base
