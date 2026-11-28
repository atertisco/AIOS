#!/bin/sh
# Linux / macOS / WSL
set -e
nasm -f bin -I src/ src/bootx64.asm -o BOOTX64.EFI
nasm -f bin -I src/ -DUSE_MP src/bootx64.asm -o BOOTX64_MP.EFI
ls -l BOOTX64.EFI BOOTX64_MP.EFI
