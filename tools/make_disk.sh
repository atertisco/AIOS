#!/bin/bash
# make_disk.sh <BOOTX64.EFI> <qwen35.asmbin> <out.img>   (Linux/WSL; needs dosfstools + mtools + fdisk)
set -e
EFI=$1; MODEL=$2; OUT=${3:-aios.img}
MB=$(( ( $(stat -c %s "$MODEL") + $(stat -c %s "$EFI") ) / 1048576 + 64 ))
rm -f "$OUT"; truncate -s ${MB}M "$OUT"
echo 'start=2048, type=0c, bootable' | sfdisk "$OUT" >/dev/null
OFF=$((2048*512))
mkfs.vfat -F 32 --offset 2048 "$OUT" >/dev/null
export MTOOLS_SKIP_CHECK=1
mmd -i "$OUT@@$OFF" ::/EFI ::/EFI/BOOT
mcopy -i "$OUT@@$OFF" "$EFI" ::/EFI/BOOT/BOOTX64.EFI
mcopy -i "$OUT@@$OFF" "$MODEL" ::/qwen35.asmbin
[ -n "$4" ] && mcopy -i "$OUT@@$OFF" "$4" ::/system.txt
echo "wrote $OUT (${MB} MiB)"
