/*
 * int8 kernels. Tensors are HWC (channels last), every zero point is 0.
 * The arithmetic follows tools/kwsatt/intmodel.py exactly; see there for the
 * derivation of the requantization.
 *
 * Weights, biases, multipliers and shifts are read from the model blob byte by
 * byte (little-endian), so the blob can sit in flash at any alignment.
 */
#ifndef TA_KERNELS_H
#define TA_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* floor((acc * m + 2^(s-1)) / 2^s), clamped to [lo, hi]. s in [1, 62]. */
int32_t ta_requant(int32_t acc, int32_t m, int32_t s, int32_t lo, int32_t hi);

/* Little-endian int32 at byte offset 4*i of p. */
int32_t ta_read_i32(const uint8_t *p, uint32_t i);

typedef struct {
    uint32_t in_h, in_w, in_c;
    uint32_t out_h, out_w, out_c;
    uint32_t k_h, k_w, stride_h, stride_w, pad_top, pad_left;
    uint32_t groups;
    int32_t act_min, act_max;
    const uint8_t *bias;    /* int32[out_c] */
    const uint8_t *mult;    /* int32[out_c] */
    const uint8_t *shift;   /* int32[out_c] */
    const int8_t *weights;  /* [out_c][k_h][k_w][in_c / groups] */
} ta_conv_params;

/* Standard (groups = 1), depthwise (groups = in_c = out_c) or grouped conv. */
void ta_conv2d(const ta_conv_params *p, const int8_t *in, int8_t *out);

/* Global average pool: (h, w, c) -> (c). */
void ta_global_avg_pool(uint32_t h, uint32_t w, uint32_t c, int32_t mult, int32_t shift,
                        int32_t act_min, int32_t act_max, const int8_t *in, int8_t *out);

/* Fully connected with per-output requantization to int32 (logits). */
void ta_fc_int32(uint32_t in_n, uint32_t out_n, const uint8_t *bias, const uint8_t *mult,
                 const uint8_t *shift, const int8_t *weights, const int8_t *in, int32_t *out);

#ifdef __cplusplus
}
#endif

#endif /* TA_KERNELS_H */
