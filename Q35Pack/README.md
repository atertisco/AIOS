# q35pack

Offline tooling for the Qwen3.5-0.8B UEFI assembly engine. .NET 10, no NuGet packages, no Python.

    dotnet build -c Release
    dotnet run -c Release -- inspect  model.safetensors --stats
    dotnet run -c Release -- pack     --model model.safetensors --tokenizer tokenizer.json --out qwen35.asmbin
    dotnet run -c Release -- verify   qwen35.asmbin --model model.safetensors
    dotnet run -c Release -- tokenize --tokenizer tokenizer.json "Hello, 123 world" [--chat] [--thinking]
    dotnet run -c Release -- ref      --model model.safetensors --tokenizer tokenizer.json --prompt "What is 2+2?" [--q8] [--dump fp.bin]
    dotnet run -c Release -- refcmp   fp.bin q8.bin

Inputs: `model.safetensors-00001-of-00001.safetensors` and `tokenizer.json` from Qwen/Qwen3.5-0.8B.

## Status

Written without a .NET SDK available, so it has NOT been compiled or run. Expect to fix a few
compile errors on the first build. Run `inspect` first and check tensor names and shapes.

## Behaviour that differs from the original pseudocode

- DeltaNet: separate `in_proj_qkv`/`in_proj_z`/`in_proj_b`/`in_proj_a` are fused as [qkv|z] and [b|a].
- conv1d weights are transposed to tap-major [4][6144].
- RMSNorm +1 fold is applied to input/post-attention/q/k/final norms, NOT to `linear_attn.norm`.
  Use `--no-fold` (pack and verify) to disable. Confirm against the reference with the layer dump.
- Header eos_token_id = 248046 (`<|im_end|>`); the main loop must also stop on 248044.
- Added tokens are stored as plain UTF-8; skip-print flag only for tokens marked special.
- `mtp.*` and `model.visual.*` are skipped (off_mtp = 0).

## Not yet written

- Assembly-side dump over UART in the same format, to compare with `ref` using `refcmp`.

`ref` runs the model straight from the safetensors (independent of the packer): BF16 weights with FP32 math,
or `--q8` to emulate the Q8_0 weights/activations of the assembly kernels. If its greedy output is coherent,
the model semantics (DeltaNet, gated attention, RoPE, norms) are right; `--dump` writes per-layer tensors for
one position so later assembly output can be compared layer by layer.
