# AIOS

**A language model that boots as an operating system.**
AIOS is a single UEFI application, written entirely in x86-64 assembly (NASM), that runs
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) on bare metal. No Linux, no Windows, no C runtime,
no linker: the firmware starts `BOOTX64.EFI`, the app loads the model from the boot volume, and you are
talking to the model on the screen the machine just lit up.

```
AIOS - Alexandru Tertisco (c) 2026 - Model: Qwen3.5-0.8B bare-metal UEFI engine (NASM)
Console grid: 120x33  (font scale 2)
Multi-core: 2 workers
Loading qwen35.asmbin from the boot volume...
System prompt: 1291 bytes (system.txt)
Net: UDP chat on 10.0.2.15:9000
Ready. Type a message, or /help.

you> who are you?
I am Her. I am the AIOS assistant built by Alexandru Tertisco, running inside this computer's own processor.
[25 tokens, 39.4 tok/s]
```

## Highlights

- **About 100 KB of code, all assembly.** The inference engine (24 layers: 18 Gated DeltaNet + 6 gated GQA attention),
  the tokenizer (regex pre-tokenizer + byte-pair merges), the sampler, the console, the network stack and the PE32+
  header are hand-written NASM. `nasm -f bin` emits the `.EFI` file directly.
- **Q8_0 weights and activations, AVX2 + FMA + F16C kernels.** About 40 tokens/s on one core, about 50 with two
  worker cores (QEMU + WHPX on the author's machine).
- **Verified against an independent reference.** On the real weights, the top-5 next-token logits match a float
  reference implementation (the `q35pack ref --q8` tool in this repo) to within 0.07. See [Validation](#validation).
- **Own graphics console.** Picks a GOP video mode, draws an 8x16 Unifont bitmap font, scales it to the screen,
  and keeps a 4096-line scrollback (PgUp/PgDn/Home/End).
- **Chat over UDP.** An SNP network stack (ARP + IPv4 + UDP, about 400 lines) streams the reply back one datagram
  per token. A small .NET client is included.
- **A system prompt and a persona.** `system.txt` on the boot volume is loaded at start-up (the included one makes the
  model "Her", the voice of AIOS); `/system` changes it at run time.
- **Everything else is .NET.** The offline packer and reference (`q35pack`) and the UDP client are C#, no NuGet packages,
  no Python.

## Status

Working and tested in **QEMU** (OVMF firmware, with and without WHPX acceleration), on real model weights.
**Not yet tried on physical hardware.** The multi-core build works in QEMU with 2 workers; it spin-waits, so keep
the single-core build as the fallback.

## Quick start

You need: NASM 2.14+, .NET 10 SDK (for the packer), the Qwen3.5-0.8B files `model.safetensors` and `tokenizer.json`
from Hugging Face, and QEMU or a USB stick. This repository does **not** contain model weights.

**1. Pack the model** (once, about 775 MiB output):

```
cd q35pack
dotnet run -c Release -- pack --model ..\model\model.safetensors --tokenizer ..\model\tokenizer.json --out ..\qwen35.asmbin
```

**2. Build the EFI application** (or use the files in `prebuilt/`):

```
nasm -f bin -I src\ src\bootx64.asm -o BOOTX64.EFI                 :: single core
nasm -f bin -I src\ -DUSE_MP src\bootx64.asm -o BOOTX64_MP.EFI     :: multi-core (EFI_MP_SERVICES)
```

`build.cmd` / `build.sh` do the first one.

**3a. Real machine:** format a USB stick FAT32 with Secure Boot off on the target, and copy

```
\EFI\BOOT\BOOTX64.EFI      <- the file you built
\qwen35.asmbin             <- the packed model
\system.txt                <- optional system prompt
```

Needs an x86-64 CPU with AVX2, FMA and F16C (Intel Haswell / AMD Zen or newer) and about 1.1 GiB of free RAM.

**3b. QEMU on Windows** (QEMU's `fat:` folders are limited to about 500 MB, so use a disk image):

```
tools\make_vhd.cmd BOOTX64.EFI ..\qwen35.asmbin aios.vhd system.txt   :: run as Administrator (uses diskpart)
tools\run_qemu.cmd aios.vhd                                           :: WHPX acceleration; add "tcg" for software emulation
```

Enable the *Windows Hypervisor Platform* optional feature (and reboot) for WHPX. Edit the two paths at the top of
`run_qemu.cmd` if QEMU is installed elsewhere. For the multi-core build use `BOOTX64_MP.EFI` and a larger `-smp`.

**3c. QEMU on Linux / WSL:** `tools/make_disk.sh BOOTX64.EFI qwen35.asmbin aios.img [system.txt]`, then `tools/run_qemu.sh aios.img`.

## Using it

Type a message at the `you>` prompt. Esc stops a reply. Type `/help` for the list:

| Command | Effect |
|---|---|
| `/clear` | forget the conversation (the system prompt stays) |
| `/greedy`, `/sample` | always take the most likely token, or sample (temp 0.7, top-k 20, top-p 0.8, presence penalty 1.5) |
| `/max [N]` | show or set the longest reply, 16 to 4096 tokens (default 2048) |
| `/system [text\|off]` | show, replace or remove the system prompt (resets the chat) |
| `/ip [a.b.c.d]` | show or set the IP address used for UDP chat |
| `/font N` | text size 1 to 8 |
| `/mode [N]` | list the firmware's video modes, or switch to mode N |
| `/tok <text>` | token ids of `<text>` |
| `/say <id>` | text of one token id |
| `/probe <id>`, `/top5 <text>` | the 5 best next-token logits (debugging, comparison with the reference) |
| `/quit` | return to the firmware |
| PgUp, PgDn, Home, End, arrows | scroll back through the last 4096 lines |

The default video mode is capped at 1920x1080 so the console fits a normal monitor or QEMU window.

### Chat over UDP

The app listens on UDP port 9000. Each datagram is one typed line; the reply streams back, one datagram per token,
and a datagram holding the single byte `0x04` ends the reply. Commands work except `/quit`, `/mode` and `/font`.
The IP address is static (10.0.2.15, what QEMU user networking expects; change it with `/ip`). There is no DHCP.

`tools\run_qemu.cmd` forwards host port 9000 to the guest. Then:

```
cd tools\UdpChat
dotnet run                     :: or: dotnet run -- <host> <port>
```

### System prompt

If `system.txt` (UTF-8, up to 3000 bytes) is in the root of the boot volume it is loaded at start-up and placed in
front of every fresh conversation. The `system.txt` in this repo gives the model a name and a short personality, written
in the first person because a 0.8B model copies the wording it is given.

## Validation

Everything was checked against independent implementations; `tests/run_tests.sh` reproduces the native tests.

| What | How | Result |
|---|---|---|
| 11 math kernels | 21 tests against C reference code | errors 1e-8 to 1e-6 (one polynomial at 3.5e-4) |
| Forward pass | vs. an independent C model, 4 layers, 8 positions | logit cosine similarity >= 0.99996 |
| Pre-tokenizer | 20,008 random strings against the Qwen regex | 0 mismatches |
| **Real weights** | `/top5 What is the capital of France?` vs `q35pack ref --q8` | same top ids, logits within 0.065 |
| Whole app | mock UEFI firmware, OVMF boot, WHPX boot | single-core and multi-core agree exactly |

The real-weights comparison:

| id | token | AIOS | reference |
|---|---|---|---|
| 760 | "The" | 25.511 | 25.531 |
| 57590 | "Paris" | 18.764 | 18.784 |
| 3733 | "There" | 18.669 | 18.654 |
| 332 | "**" | 18.301 | 18.236 |

Small differences are expected: the assembly uses a polynomial `exp` and a different summation order.

## How it works

```
 firmware (UEFI) -> BOOTX64.EFI (PE32+, built by nasm -f bin)
                        |-- loader: reads qwen35.asmbin (+ system.txt) from the FAT volume into RAM
                        |-- tokenizer: pre-tokenizer (hand-written regex) + BPE merges, ChatML prompt
                        |-- engine: 18 x Gated DeltaNet + 6 x gated GQA attention, Q8_0, AVX2/FMA/F16C
                        |-- sampler: greedy, or temperature / top-k / top-p / presence penalty
                        |-- console: GOP framebuffer, Unifont 8x16, scrollback ring, UTF-8 / UTF-16
                        '-- network: SNP, ARP + IPv4 + UDP chat on port 9000
```

Memory: about 775 MiB of model plus 215 MiB of state (192 MiB of that is the KV cache for an 8192-token context).
The PE image has no relocations (everything is RIP-relative), so the firmware can load it anywhere.

## Repository layout

```
src/          assembly sources (bootx64.asm is the entry file; the rest is %included)
prebuilt/     BOOTX64.EFI and BOOTX64_MP.EFI built from src/
tools/        make_vhd.cmd, make_disk.sh, run_qemu.cmd, run_qemu.sh
tests/        native kernel / forward-pass / tokenizer tests, mock-firmware harness
q35pack/      .NET packer (safetensors -> qwen35.asmbin) and float reference implementation
UdpChat/      .NET client
system.txt    the "Her" persona prompt
build.cmd, build.sh
```

`q35pack` commands: `inspect`, `pack`, `verify`, `tokenize`, `ref`, `refcmp` (run it without arguments for usage).

### Building and testing the sources

`tests/run_tests.sh` needs Linux with an AVX2 CPU, NASM, GCC and Python 3. It assembles the kernels and the forward pass
into native test programs and checks them against C reference code. The optional mock-firmware test (instructions inside
the script) runs the whole application natively against a fake UEFI and a toy model.

## Limitations

- **Never run on physical hardware yet.** Real firmware may differ (network cards, video modes, page protections).
- **It is a 0.8B model.** It is fast and entirely local, but it gets facts and code wrong, especially long code.
- **Context 8192 tokens**; the conversation is cleared when it would overflow. Replies are limited to 2048 tokens by default.
- **Networking is minimal:** static IP, IPv4 and UDP only, same subnet only, no DHCP, no ping.
- **Pre-tokenizer:** exact for ASCII; bytes >= 0x80 are all treated as letters, so some non-ASCII punctuation may split
  differently from the reference. Special tokens are not matched inside user text.
- **Console:** CJK and emoji show a replacement glyph. Words wrap mid-word at the right edge.
- **Multi-turn format:** each reply is stored with the empty `<think>` block that the official template strips from history.
- **Secure Boot** must be off on the target machine (the image is not signed).
- A reply is a stream of bytes with no end-to-end integrity: UDP chat is for a trusted local network only.

## Credits and licences

- Model: [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) by the Qwen team. The weights are not part of this
  repository; see the model card for their licence.
- Font: the bitmap glyphs in `src/font8x16.inc` come from [GNU Unifont](https://unifoundry.com/unifont/)
  (GPL-2.0-or-later with the font embedding exception, or SIL OFL-1.1).
- Code in this repository: (c) 2026 Alexandru Tertisco, under the [BSD 3-Clause License](LICENSE). The font data and the
  model weights keep their own licences, as described above.
