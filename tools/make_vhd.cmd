@echo off
rem Windows (run as Administrator): builds a 1.1 GB FAT32 VHD containing the EFI app and the model,
rem for use with QEMU (-drive file=aios.vhd,format=vpc).  UNTESTED on Windows (the Linux equivalent make_disk.sh was tested).
rem usage: make_vhd.cmd C:\path\BOOTX64.EFI C:\path\qwen35.asmbin C:\path\aios.vhd [C:\path\system.txt]
set EFI=%~f1
set MODEL=%~f2
set VHD=%~f3
set DL=X:
(
echo create vdisk file="%VHD%" maximum=1100 type=fixed
echo select vdisk file="%VHD%"
echo attach vdisk
echo create partition primary
echo format fs=fat32 quick label=AIOS
echo assign letter=X
) > "%TEMP%\mkvhd1.txt"
diskpart /s "%TEMP%\mkvhd1.txt" || exit /b 1
mkdir %DL%\EFI\BOOT
copy /y "%EFI%" %DL%\EFI\BOOT\BOOTX64.EFI
copy /y "%MODEL%" %DL%\qwen35.asmbin
if not "%~4"=="" copy /y "%~f4" %DL%\system.txt
(
echo select vdisk file="%VHD%"
echo detach vdisk
) > "%TEMP%\mkvhd2.txt"
diskpart /s "%TEMP%\mkvhd2.txt"
echo done: %VHD%
