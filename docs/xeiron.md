# XEIRON text models

This fork loads Muse Glimmer 1.5 text weights, the tokenizer and the chat template directly from a local XEIRON container. Use the same model option as for GGUF.

```sh
llama-server -m Muse-Glimmer-1.5-30B-A3-L.xeiron -ngl 0 -c 4096
llama-server -m Muse-Glimmer-1.5-30B-A3-L.xeiron -ngl 99
```

The first command uses CPU inference. The second requires a CUDA build and sufficient VRAM. Specify a smaller context if required.

The loader checks the header, TOC SHA-256, required features, tensor shapes and byte ranges. It does not authenticate the file or hash the full payload. Use trusted files. Vision tensors are skipped.

## Draft model

Containers that include a DFlash2 draft can use it for speculative decoding. Add `#dflash` to the same path. The speculative type is detected from the metadata.

```sh
llama-server -m Muse-Glimmer-1.5-30B-A3-L.xeiron -md Muse-Glimmer-1.5-30B-A3-L.xeiron#dflash -ngl 99 -ngld 99 --spec-draft-n-max 15
```

The draft shares the token embeddings and the output matrix of the target. Text can differ from a run without the draft when two tokens are nearly tied, because each batch size rounds differently.

## Format

The reader supports 256-weight blocks with eight ring scales, T2/T3/T4 trellis weights without centers and P3/P4/P5/P6 polar weights with centers. It repacks weight sections into contiguous blocks during loading, so direct mmap and direct I/O are disabled. The CPU implementation is a correctness reference.

## CUDA

Device weights have four contiguous sections for indices, ring scales, optional centers and gravity. Their total size matches the CPU blocks. Use the backend tensor transfer functions for host access. They translate offsets, including partial transfers and aligned views. A direct device copy is valid for complete matching buffers. Copies of views use the backend fallback. Multiplication and row lookup require contiguous matrices. The transfer path uses stream-ordered CUDA allocations with up to 8 MiB of temporary storage per transfer.

GET_ROWS uses the original FP32 table. MUL_MAT quantizes FP32 activations to signed int8 with one scale per 32 values. Each warp decodes rings from the original trellis codes or a quantized polar table. Polar centers use the sum of the original activations. Batches of 1-3 tokens use DP4A with one row per warp. On Ampere or newer, matrices with a multiple of 16 rows use m16n8k32 tensor cores for 6-16 tokens with trellis weights and 5-16 tokens with polar weights. The polar kernel sums the original input once per 256 weights and applies the center before the final table scale. Other batches of 4-16 tokens share activation reads across four rows. Trellis batches above 16 tokens decode the packed weights straight into shared memory. On Ampere or newer CUDA builds, larger polar batches expand up to 64 MiB of int8 weights per tile plus scales and use m16n8k32 tensor cores. The per-ring integer results are scaled and accumulated in FP32. Other builds use tiled FP16 cuBLAS for large batches.

Muse Glimmer schedules the separate T4 query, key and value products together for short batches. The CUDA backend can share one input quantization and one kernel launch across two or three consecutive T3 or T4 projections of the same type with the same input. This also covers compatible FFN gate and up projections. Each projection keeps its own weights and output buffer. This path requires row counts divisible by 16 and either one token or 6-16 tokens with Ampere MMA support. The attention gate can have a different weight type and runs separately.

Set `GGML_CUDA_XEIRON_REF=1` before starting the process to use the original FP32 products for up to 16 tokens and FP16 cuBLAS for larger batches. Both modes use the same device storage. Use the CPU backend to check the layout independently. The int8 paths introduce rounding differences and are not bitwise equivalent to the reference.

**Process limit.** Each trellis bit depth has one immutable table per process. If its points or scale differ, loading fails even after the first model is unloaded. Use a separate process for incompatible tables. Quantization, model splitting across files and multi-GPU row or tensor partitioning are unsupported.

For CPU tests, build `test-xeiron` and run `python tests/test-xeiron.py build/bin/test-xeiron`. The test generates small models and damaged files. The optional `tests/test-xeiron-reference.py` compares real weights against NumPy and the original BF16 tensors. Use `test-backend-ops -b CPU -o MUL_MAT,GET_ROWS -p xe_ -j 1` for the seven weight types. On a CUDA machine replace `CPU` with `CUDA0` and confirm all 202 cases ran.
