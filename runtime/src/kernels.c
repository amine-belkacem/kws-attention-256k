#include "ta/kernels.h"

/* floor(x / 2^s) without relying on the implementation-defined right shift of
 * a negative signed value: for x < 0, ~x = -x - 1 >= 0 and
 * floor(x / 2^s) = ~floor(~x / 2^s). */
static int64_t floor_shift(int64_t x, int32_t s)
{
    if (x >= 0) {
        return x >> s;
    }
    return ~((~x) >> s);
}

int32_t ta_requant(int32_t acc, int32_t m, int32_t s, int32_t lo, int32_t hi)
{
    /* |acc * m| < 2^31 * 2^31 = 2^62 and the rounding term is at most 2^61,
     * so the sum fits in int64. */
    int64_t prod = (int64_t)acc * (int64_t)m + ((int64_t)1 << (s - 1));
    int64_t q = floor_shift(prod, s);
    if (q < lo) {
        q = lo;
    }
    if (q > hi) {
        q = hi;
    }
    return (int32_t)q;
}

int32_t ta_read_i32(const uint8_t *p, uint32_t i)
{
    const uint8_t *b = p + 4u * i;
    uint32_t u = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    /* two's complement reinterpretation without signed overflow */
    return (u <= 0x7FFFFFFFu) ? (int32_t)u : -(int32_t)(~u) - 1;
}

void ta_conv2d(const ta_conv_params *p, const int8_t *in, int8_t *out)
{
    const uint32_t cin_g = p->in_c / p->groups;
    const uint32_t cout_g = p->out_c / p->groups;
    for (uint32_t oy = 0; oy < p->out_h; ++oy) {
        for (uint32_t ox = 0; ox < p->out_w; ++ox) {
            for (uint32_t oc = 0; oc < p->out_c; ++oc) {
                const uint32_t ic0 = (oc / cout_g) * cin_g;
                int32_t acc = ta_read_i32(p->bias, oc);
                for (uint32_t ky = 0; ky < p->k_h; ++ky) {
                    /* input row = oy*stride + ky - pad, skipped when outside */
                    const int64_t iy = (int64_t)oy * p->stride_h + ky - p->pad_top;
                    if (iy < 0 || iy >= (int64_t)p->in_h) {
                        continue;
                    }
                    for (uint32_t kx = 0; kx < p->k_w; ++kx) {
                        const int64_t ix = (int64_t)ox * p->stride_w + kx - p->pad_left;
                        if (ix < 0 || ix >= (int64_t)p->in_w) {
                            continue;
                        }
                        const int8_t *src = in + ((uint32_t)iy * p->in_w + (uint32_t)ix) * p->in_c + ic0;
                        const int8_t *w = p->weights + ((oc * p->k_h + ky) * p->k_w + kx) * cin_g;
                        for (uint32_t ic = 0; ic < cin_g; ++ic) {
                            acc += (int32_t)src[ic] * (int32_t)w[ic];
                        }
                    }
                }
                out[(oy * p->out_w + ox) * p->out_c + oc] = (int8_t)ta_requant(
                    acc, ta_read_i32(p->mult, oc), ta_read_i32(p->shift, oc), p->act_min, p->act_max);
            }
        }
    }
}

void ta_global_avg_pool(uint32_t h, uint32_t w, uint32_t c, int32_t mult, int32_t shift,
                        int32_t act_min, int32_t act_max, const int8_t *in, int8_t *out)
{
    for (uint32_t ch = 0; ch < c; ++ch) {
        int32_t sum = 0; /* at most 127 * h * w, far from int32 limits for real sizes */
        for (uint32_t i = 0; i < h * w; ++i) {
            sum += in[i * c + ch];
        }
        out[ch] = (int8_t)ta_requant(sum, mult, shift, act_min, act_max);
    }
}

void ta_fc_int32(uint32_t in_n, uint32_t out_n, const uint8_t *bias, const uint8_t *mult,
                 const uint8_t *shift, const int8_t *weights, const int8_t *in, int32_t *out)
{
    for (uint32_t o = 0; o < out_n; ++o) {
        int32_t acc = ta_read_i32(bias, o);
        const int8_t *w = weights + o * in_n;
        for (uint32_t i = 0; i < in_n; ++i) {
            acc += (int32_t)in[i] * (int32_t)w[i];
        }
        out[o] = ta_requant(acc, ta_read_i32(mult, o), ta_read_i32(shift, o), INT32_MIN, INT32_MAX);
    }
}
