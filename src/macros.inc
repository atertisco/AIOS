; macros.inc - calling-convention helpers (Microsoft x64 ABI; entry RSP = 8 mod 16)
%macro PROLOGUE 0
push rbx
push rbp
push rdi
push rsi
push r12
push r13
push r14
push r15
sub rsp, 0x48
%endmacro
%macro EPILOGUE 0
add rsp, 0x48
pop r15
pop r14
pop r13
pop r12
pop rsi
pop rdi
pop rbp
pop rbx
ret
%endmacro
; BootServices call: arguments already in RCX/RDX/R8/R9
%macro BSCALL 1
mov rax, [bs]
call [rax + %1]
%endmacro
