@echo off
rem Windows: needs nasm.exe on PATH (https://www.nasm.us).  Run from this folder.
nasm -f bin -I src\ src\bootx64.asm -o BOOTX64.EFI || exit /b 1
nasm -f bin -I src\ -DUSE_MP src\bootx64.asm -o BOOTX64_MP.EFI || exit /b 1
dir BOOTX64.EFI BOOTX64_MP.EFI
