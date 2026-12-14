/* SPDX-License-Identifier: AGPL-3.0-only
 *
 * rexl3_quant.h: the C ABI of REXL3's quantizer (libgb_quant.so, crates/quant/src/ffi.rs), version 1.
 *
 * For callers that keep tensors on the GPU: decode block-FP8 source weights, prepare input Hessians, and quantize
 * batches of tensors from device pointers. The Rust documentation in src/ffi.rs is the full contract; in short:
 *
 * - Functions return 0 (or a non-null handle) on success and -1 (or NULL) on failure; they never unwind. After a
 *   failure, rexl3_quant_last_error() gives the reason.
 * - A call that returns 0 has written every output it got a non-NULL pointer for. After a failure treat every output
 *   as unwritten.
 * - Each call synchronizes the device first and waits for its own work before returning: inputs may be reused and
 *   outputs read as soon as it returns.
 * - A context is used by one thread at a time and selects its device on the thread that creates it.
 * - Ownership: the caller owns every buffer it passes and keeps it alive for the call. The library owns contexts and
 *   prepared Hessians; free them with rexl3_quant_ctx_destroy() and rexl3_quant_prepared_destroy().
 * - Matrices are row-major. A weight W is (k x n) = (in_features x out_features), f32 on the device.
 */
#ifndef REXL3_QUANT_H
#define REXL3_QUANT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define REXL3_QUANT_ABI_VERSION 1u

/* Uncalibrated reason codes (rexl3_quant_prepared_uncalibrated, out_uncalibrated). */
#define REXL3_QUANT_CALIBRATED 0
#define REXL3_QUANT_NO_ROWS 1                /* no Hessian, or one over no rows (a cold expert) */
#define REXL3_QUANT_DEGENERATE_DIAGONAL 2    /* the Hessian's mean diagonal is not finite or below 1e-20 */
#define REXL3_QUANT_NOT_POSITIVE_DEFINITE 3  /* still indefinite after every damping retry */

typedef struct QuantCtx rexl3_quant_ctx;
typedef struct Prepared rexl3_quant_prepared;

/* The ABI version the library implements (REXL3_QUANT_ABI_VERSION). */
uint32_t rexl3_quant_abi_version(void);

/* The rates the format stores: bit t set when t / 2 bits per weight is a rate, t in 2..16. */
uint32_t rexl3_quant_rate_mask(void);

/* A context on CUDA device `device` (cuBLAS default math, no TF32); NULL on failure, with the reason in err (err_len bytes, NUL-terminated; err may
 * be NULL). */
rexl3_quant_ctx* rexl3_quant_ctx_create(int32_t device, char* err, size_t err_len);
void rexl3_quant_ctx_destroy(rexl3_quant_ctx* ctx);

/* Copies the last error into buf (len bytes, NUL-terminated, cut to fit); returns its full length, 0 when the last
 * call succeeded. */
size_t rexl3_quant_last_error(const rexl3_quant_ctx* ctx, char* buf, size_t len);

/* out[i, j] = value(fp8[i, j]) * scale[i / block_rows, j / block_cols] (E4M3FN codes; f32 scales, row-major,
 * ceil(cols / block_cols) per row of blocks: a checkpoint's weight_scale_inv). All pointers are device memory. */
int32_t rexl3_quant_dequant_fp8_dev(rexl3_quant_ctx* ctx, const uint8_t* fp8, const float* scale, float* out, size_t rows,
                                    size_t cols, size_t block_rows, size_t block_cols);

/* Prepares an input Hessian of k inputs (a multiple of 128): h_sum (k x k f32, device) summed over `count` rows (NULL or
 * count 0: no calibration rows), su the k input signs (host; NULL: all +1). sigma_reg: damping share (default 0.025); energy_order
 * and refit (0/1) as the tensors will be quantized. NULL on failure; an uncalibrated Hessian is not a failure. */
rexl3_quant_prepared* rexl3_quant_prepare_dev(rexl3_quant_ctx* ctx, const float* h_sum, size_t k, uint64_t count, const float* su,
                                              double sigma_reg, int32_t energy_order, int32_t refit);
/* The prepared Hessian's uncalibrated reason code; -1 for NULL. */
int32_t rexl3_quant_prepared_uncalibrated(const rexl3_quant_prepared* p);
void rexl3_quant_prepared_destroy(rexl3_quant_prepared* p);

/* Quantizes `batch` tensors W[b] (k x n f32) with preps[b] and output signs sv[b] (n, host; sv NULL: all +1) at `bits`
 * per weight; ptrs_are_device (0/1) says whether w[b] and out_trellis[b] are device or host memory. Outputs, each array
 * or entry may be NULL to skip it:
 *   out_trellis[b]       k/16 * n/16 * 16 * bits int16 words
 *   out_suh[b], out_svh  k / n fp16 bit patterns (host)
 *   out_proxy_err[b]     the tensor's proxy error (host)
 *   out_uncalibrated[b]  its reason code (host)
 *   out_decoded_bf16[b]  the weight the stored tensor decodes to, bf16 (device), k x n, or n x k with decoded_transpose
 * buf_rows: a multiple of 16 (default 128); refit, refit_guard, gscale, energy_order, fast_sweep: 0/1 (fast_sweep is a
 * cheaper encoder for trial runs only); refit_rounds: default 2. Holds one f32 copy of every weight on the device. */
int32_t rexl3_quant_encode_batch_dev(rexl3_quant_ctx* ctx, size_t batch, const rexl3_quant_prepared* const* preps,
                                     const float* const* w, const float* const* sv, size_t k, size_t n, double bits,
                                     size_t buf_rows, int32_t refit, size_t refit_rounds, int32_t refit_guard, int32_t gscale,
                                     int32_t energy_order, int32_t fast_sweep, int16_t* const* out_trellis,
                                     uint16_t* const* out_suh, uint16_t* const* out_svh, uint16_t* const* out_decoded_bf16,
                                     double* out_proxy_err, int32_t ptrs_are_device, int32_t decoded_transpose,
                                     int32_t* out_uncalibrated);

#ifdef __cplusplus
}
#endif

#endif /* REXL3_QUANT_H */
