#!/bin/sh
# Linux: boot a disk image made by make_disk.sh.  Serial console on stdio (type here; output appears here).
# Add  -enable-kvm -cpu host  for full speed.
exec qemu-system-x86_64 -machine q35 -cpu max -m 3072 -smp 2 -bios /usr/share/ovmf/OVMF.fd \
  -drive file="${1:-aios.img}",format=raw -nographic -netdev user,id=n0,hostfwd=udp::9000-:9000 -device virtio-net-pci,netdev=n0
