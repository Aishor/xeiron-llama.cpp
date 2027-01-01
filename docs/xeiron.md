# XEIRON models

> **Experiment, not maintained.** This branch is a proof that llama.cpp can open `.xeiron` files directly. It is frozen on an old llama.cpp commit, works with Muse Glimmer 1.5 only and was tested on a single card (RTX 5070 Ti). Use it at your own risk. The maintained engine is [XEIRON](https://github.com/Aishor/xeiron).
>
> **License.** llama.cpp stays under the MIT license (see `LICENSE`). The XEIRON additions and changes in this branch are under GPL-3.0-only (see `LICENSE-XEIRON`), so a build that includes them is distributed under the GPL. Commercial license: xeiron.forge@gmail.com. Models: [huggingface.co/Xeiron](https://huggingface.co/Xeiron).
>
> Build as usual llama.cpp: `cmake -B build -DGGML_CUDA=ON` and `cmake --build build --config Release`.

This fork loads Muse Glimmer 1.5 text weights, the tokenizer and the chat template directly from a local XEIRON container. Use the same model option as for GGUF.

```sh
llama-server -m Muse-Glimmer-1.5-30B-A3-L.xeiron -ngl 0 -c 4096
llama-server -m Muse-Glimmer-1.5-30B-A3-L.xeiron -ngl 99
```

The first command uses CPU inference. The second requires a CUDA build and sufficient VRAM. Specify a smaller context if required.

The loader checks the header, TOC SHA-256, required features, tensor shapes and byte ranges. It does not authenticate the file or hash the full payload. Use trusted files. The text loader skips vision tensors unless a separate projector is requested.

## Images

For Muse Glimmer 1.5 A3-L, append `#vision` to the same local filename for the projector. The suffix selects the embedded vision tower. No separate GGUF or conversion step is required.

```sh
llama-server -m Muse-Glimmer-1.5-30B-A3-L.xeiron --mmproj "Muse-Glimmer-1.5-30B-A3-L.xeiron#vision" -ngl 99 -c 8192 -np 1
llama-mtmd-cli -m Muse-Glimmer-1.5-30B-A3-L.xeiron --mmproj "Muse-Glimmer-1.5-30B-A3-L.xeiron#vision" --image tools/mtmd/test-1.jpeg -p "Describe the image." -ngl 99 -c 8192
```

The multimodal CLI enables Jinja for the embedded Muse chat template. An explicit `--no-jinja` conflicts with this template.

The vision loader checks the Muse 1.5 configuration and the complete set of `visual.*` tensors. It splits the two temporal slices of the patch convolution, interleaves Q and K rows and biases for RoPE, and converts BF16 parameters to F16 or F32. All 303 compressed projections use T4C and a normalized 64-wide Hadamard transform. Q, K and V reuse one rotated input per layer.

Use `--no-mmproj-offload` to run the projector on the CPU when GPU memory is limited. The CPU decoder prioritizes correctness and can be very slow for images. The default Muse limit is 1024 image tokens. Large images and a draft model require additional memory. Only still images were evaluated.

With one slot on the same 16 GB RTX 5070 Ti, `-ngl 99 -fa on -b 1024 -ub 512 -fit off` and a 900 x 700 image, the observed peaks were 13948 MiB at `-c 8192` and 14312 MiB at `-c 34816`. Adding the draft options below raised these to 15510 and 15846 MiB. The latter leaves little headroom. These are sampled device totals for this workload, not guaranteed capacity limits.

On three images (1826 tokens), mean per-token cosine similarity to the F16 projector was 0.9807 for T4C and 0.9769 for Q4_K_M on an RTX 5070 Ti. The individual means for T4C were 0.9455 on `test-1.jpeg`, 0.9868 on a generated table and 0.9925 on a generated chart. The JPEG fell below the 0.98 quality target. These measurements do not establish F16 equivalence.

### On-demand weights

`--mmproj-on-demand` keeps the projector weights in RAM and uploads them only while an image is encoded. With a draft model on the same device, the projector is written over the draft weights and the draft is restored afterwards from a copy in RAM. Its context and KV cache are not touched. Without a draft, or if the projector does not fit, a temporary buffer is used. The compute buffer of the projector stays allocated. Only vision projectors are supported.

## Optional parts

`llama-server` can take the parts from the model path and change them while it runs:

```sh
llama-server -m Muse-Glimmer-1.5-30B-A3-L.xeiron --xeiron-parts draft,vision --spec-draft-n-max 15 -ngl 99 -c 32768 -np 1
curl http://127.0.0.1:8080/xeiron/parts
curl http://127.0.0.1:8080/xeiron/parts -d '{"draft": false, "vision": true}'
```

`--xeiron-parts none` starts with the text model only. A change keeps the main model loaded but clears its KV cache and the RAM prompt cache, so the next request reads its whole prompt again. The server answers 503 while a request is running. If the new parts do not load, the previous ones are restored and the request fails.

## Draft model

Containers that include a DFlash2 draft can use it for speculative decoding. Add `#dflash` to the same path. The speculative type is detected from the metadata.

```sh
llama-server -m Muse-Glimmer-1.5-30B-A3-L.xeiron -md Muse-Glimmer-1.5-30B-A3-L.xeiron#dflash -ngl 99 -ngld 99 --spec-draft-n-max 15
```

The draft shares the token embeddings and the output matrix of the target. Text can differ from a run without the draft when two tokens are nearly tied, because each batch size rounds differently.

## Format

The reader supports 256-weight blocks with eight ring scales, T2/T3/T4 trellis weights without centers, T4C trellis weights with centers (136 bytes per block) and P3/P4/P5/P6 polar weights with centers. It repacks weight sections into contiguous blocks during loading, so direct mmap and direct I/O are disabled. The CPU implementation is a correctness reference.

## CUDA

Device weights have four contiguous sections for indices, ring scales, optional centers and gravity. Their total size matches the CPU blocks. Use the backend tensor transfer functions for host access. They translate offsets, including partial transfers and aligned views. A direct device copy is valid for complete matching buffers. Copies of views use the backend fallback. Multiplication and row lookup require contiguous matrices. The transfer path uses stream-ordered CUDA allocations with up to 8 MiB of temporary storage per transfer.

GET_ROWS uses the original FP32 table. MUL_MAT quantizes FP32 activations to signed int8 with one scale per 32 values. Each warp decodes rings from the original trellis codes or a quantized polar table. T4C shares the T4 lookup table. T4C and polar centers use the sum of the original activations. Batches of 1-3 tokens use DP4A with one row per warp. On Ampere or newer, matrices with a multiple of 16 rows use m16n8k32 tensor cores for 6-16 tokens without centers and 5-16 tokens with centers. The centered kernel sums the original input once per 256 weights and applies the center before the final table scale. Other batches of 4-16 tokens share activation reads across four rows. Trellis batches above 16 tokens decode the packed weights straight into shared memory. On Ampere or newer CUDA builds, larger polar batches expand up to 64 MiB of int8 weights per tile plus scales and use m16n8k32 tensor cores. The per-ring integer results are scaled and accumulated in FP32. Other builds use tiled FP16 cuBLAS for large batches.

Muse Glimmer schedules the separate T4 query, key and value products together for short batches. The CUDA backend can share one input quantization and one kernel launch across two or three consecutive T3 or T4 projections of the same type with the same input. This also covers compatible FFN gate and up projections. Each projection keeps its own weights and output buffer. This path requires row counts divisible by 16 and either one token or 6-16 tokens with Ampere MMA support. The attention gate can have a different weight type and runs separately.

Set `GGML_CUDA_XEIRON_REF=1` before starting the process to use the original FP32 products for up to 16 tokens and FP16 cuBLAS for larger batches. Both modes use the same device storage. Use the CPU backend to check the layout independently. The int8 paths introduce rounding differences and are not bitwise equivalent to the reference.

**Process limit.** Each trellis bit depth has one immutable table per process. If its points or scale differ, loading fails even after the first model is unloaded. Use a separate process for incompatible tables. Quantization, model splitting across files and multi-GPU row or tensor partitioning are unsupported.

For CPU tests, build `test-xeiron` and run `python tests/test-xeiron.py build/bin/test-xeiron`. The test generates small models and damaged files. The optional `tests/test-xeiron-reference.py` compares real weights against NumPy and the original BF16 tensors. Use `test-backend-ops -b CPU -o MUL_MAT,GET_ROWS -p xe_ -j 1` for the eight weight types. On a CUDA machine replace `CPU` with `CUDA0` and confirm all 231 cases ran, including T4C batches of 1, 16, 17, 65, 512 and 4096 tokens.
