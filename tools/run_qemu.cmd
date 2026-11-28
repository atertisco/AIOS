@echo off
rem Windows: boots a disk image under QEMU + OVMF with WHPX hardware acceleration.
rem usage: run_qemu.cmd aios.vhd          (add "tcg" as 2nd argument for slow software emulation)
rem Adjust the two paths if QEMU is installed elsewhere.
set QEMU="C:\Program Files\qemu\qemu-system-x86_64.exe"
set FW="C:\Program Files\qemu\share\edk2-x86_64-code.fd"
if /i "%2"=="tcg" goto tcg
%QEMU% -machine q35 -accel whpx,kernel-irqchip=off -cpu qemu64,+avx,+avx2,+fma,+f16c,+xsave -m 3072 -smp 2 ^
  -drive if=pflash,format=raw,readonly=on,file=%FW% ^
  -drive file=%1,format=vpc ^
  -netdev user,id=n0,hostfwd=udp::9000-:9000 -device virtio-net-pci,netdev=n0
goto :eof
:tcg
%QEMU% -machine q35 -cpu max -m 3072 -smp 2 ^
  -drive if=pflash,format=raw,readonly=on,file=%FW% ^
  -drive file=%1,format=vpc ^
  -netdev user,id=n0,hostfwd=udp::9000-:9000 -device virtio-net-pci,netdev=n0
