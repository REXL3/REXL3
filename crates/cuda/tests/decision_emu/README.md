# Running the Nemotron Decision kernel sources on the CPU

`csrc/decision_glue.cu`, `csrc/decision_rope.cu` and `csrc/decision_attn.cu` were written on a machine with no `nvcc`
and no GPU. This folder runs their **source text** on the CPU, so their logic is checked before a device sees them.

```bash
REXL3_DECISION_KERNEL_CHECK=1 cargo test -p gb-cuda --test decision_kernel_sources -- --nocapture
```

It needs `python3` and a C++17 compiler (`c++`, or the one named by `CXX`). Without the variable the test passes
without doing anything, so the normal test run needs neither.

## What it does

1. `emulate.py` copies each `.cu` file and rewrites only its launch statements:
   `kernel<<<grid, threads, shared, stream>>>(args);` becomes `gb_emu::launch(grid, threads, shared, stream, ...)`.
   Nothing else in the kernel source is touched.
2. The copies are compiled as host C++17 (the standard `nvcc` builds them with) against the stand-in headers here,
   with floating-point contraction off (the kernels are built with `--fmad=false`).
3. `driver.cpp` calls every launcher on fixed inputs and writes inputs and outputs to a tape.
4. `tests/decision_kernel_sources.rs` reads the tape and compares each output, **bit for bit**, with the host twin in
   `src/decision_glue.rs`, `src/decision_rope.rs` and `src/decision_attn.rs`.

| File | What it stands in for |
| --- | --- |
| `cuda_runtime.h` | Blocks and threads (one host thread per CUDA thread), `__syncthreads` as a barrier, `__shared__` storage, the warp shuffle |
| `cuda_fp16.h` | `__half` and its conversions |
| `cuda_bf16.h` | Empty: the kernels read bf16 as raw `uint16_t` and need no bf16 type |
| `driver.cpp` | The fixed inputs, the calls and the tape |
| `emulate.py` | The rewrite, the compile and the run |

## What a pass means

- The kernels' index arithmetic, reduction order, masking, online softmax and rounding do what the twins do, across
  block and tile boundaries too.
- No launch deadlocks, and none reads or writes outside its buffers, under this execution model.

## What a pass does not mean

- That `nvcc` accepts the files. Only a CUDA build shows that.
- That a GB10 computes the same bits. `tests/decision_kernels.rs` is that gate, and it runs only on a device. On a
  device SwiGLU and attention differ from the twins in the last place (`expf`), and that test allows for it.
- Anything about speed.

When a kernel changes, change its twin in the same commit and run this check again.
