/*
 * Kernel tests with hand-computed values (the same cases as
 * tests/python/test_intmodel.py, so C and NumPy are checked on identical
 * numbers).
 */
#include <stdint.h>
#include <string.h>

#include "check.h"
#include "ta/kernels.h"
#include "ta/model.h"

/* little-endian int32 array for blob-style parameters */
static void put_i32(uint8_t *dst, const int32_t *v, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t u = (uint32_t)v[i];
        dst[4 * i + 0] = (uint8_t)(u & 0xFFu);
        dst[4 * i + 1] = (uint8_t)((u >> 8) & 0xFFu);
        dst[4 * i + 2] = (uint8_t)((u >> 16) & 0xFFu);
        dst[4 * i + 3] = (uint8_t)((u >> 24) & 0xFFu);
    }
}

#define M_HALF 1073741824 /* 2^30 with shift 31 = x0.5 */
#define M_ONE 1073741824  /* 2^30 with shift 30 = x1   */

static void test_requant(void)
{
    /* x0.5: floor((acc + 1) / 2) -> 3 -> 2 (1.5 up), -3 -> -1 (-1.5 up), 4 -> 2 */
    CHECK_EQ_U("requant 3 x0.5", (uint32_t)ta_requant(3, M_HALF, 31, -127, 127), 2u);
    CHECK_TRUE("requant -3 x0.5 = -1", ta_requant(-3, M_HALF, 31, -127, 127) == -1);
    CHECK_EQ_U("requant 4 x0.5", (uint32_t)ta_requant(4, M_HALF, 31, -127, 127), 2u);
    /* x1 then ReLU clamp [0, 127] */
    CHECK_EQ_U("requant 5 x1", (uint32_t)ta_requant(5, M_ONE, 30, 0, 127), 5u);
    CHECK_EQ_U("requant -5 relu", (uint32_t)ta_requant(-5, M_ONE, 30, 0, 127), 0u);
    CHECK_EQ_U("requant 300 sature", (uint32_t)ta_requant(300, M_ONE, 30, 0, 127), 127u);
    /* extreme: acc = -2^31, m = 2^31 - 1, s = 31
     * (-2^62 + 2^31 + 2^30) / 2^31 = -2^31 + 1.5 -> floor -> -2147483647 */
    CHECK_TRUE("requant extreme sans debordement",
               ta_requant(INT32_MIN, INT32_MAX, 31, INT32_MIN, INT32_MAX) == -2147483647);
}

static void test_read_i32(void)
{
    const uint8_t minus_one[4] = {0xFF, 0xFF, 0xFF, 0xFF};
    const uint8_t int_min[4] = {0x00, 0x00, 0x00, 0x80};
    const uint8_t one[4] = {0x01, 0x00, 0x00, 0x00};
    CHECK_TRUE("lecture -1", ta_read_i32(minus_one, 0) == -1);
    CHECK_TRUE("lecture INT32_MIN", ta_read_i32(int_min, 0) == INT32_MIN);
    CHECK_TRUE("lecture 1", ta_read_i32(one, 0) == 1);
}

static ta_conv_params unit_conv(uint8_t *bias, uint8_t *mult, uint8_t *shift, uint32_t out_c)
{
    int32_t zeros[4] = {0, 0, 0, 0}, ms[4] = {M_ONE, M_ONE, M_ONE, M_ONE}, ss[4] = {30, 30, 30, 30};
    put_i32(bias, zeros, out_c);
    put_i32(mult, ms, out_c);
    put_i32(shift, ss, out_c);
    ta_conv_params p;
    memset(&p, 0, sizeof p);
    p.out_c = out_c;
    p.groups = 1;
    p.stride_h = p.stride_w = 1;
    p.act_min = -127;
    p.act_max = 127;
    p.bias = bias;
    p.mult = mult;
    p.shift = shift;
    return p;
}

static void test_conv_2x2(void)
{
    /* 1 2 3 / 4 5 6 / 7 8 9 with kernel [1 0; 0 1] -> [[6, 8], [12, 14]] */
    uint8_t b[16], m[16], s[16];
    const int8_t in[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const int8_t w[4] = {1, 0, 0, 1};
    int8_t out[4] = {0};
    ta_conv_params p = unit_conv(b, m, s, 1);
    p.in_h = p.in_w = 3;
    p.in_c = 1;
    p.out_h = p.out_w = 2;
    p.k_h = p.k_w = 2;
    p.weights = w;
    ta_conv2d(&p, in, out);
    CHECK_EQ_U("conv 2x2 [0,0]", (uint32_t)out[0], 6u);
    CHECK_EQ_U("conv 2x2 [0,1]", (uint32_t)out[1], 8u);
    CHECK_EQ_U("conv 2x2 [1,0]", (uint32_t)out[2], 12u);
    CHECK_EQ_U("conv 2x2 [1,1]", (uint32_t)out[3], 14u);
}

static void test_conv_pad_stride_bias(void)
{
    /* 2x2 ones, 3x3 ones, pad 1, stride 2 -> window sees the 4 ones -> 4 + bias 10 = 14 */
    uint8_t b[16], m[16], s[16];
    const int8_t in[4] = {1, 1, 1, 1};
    const int8_t w[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    const int32_t bias10 = 10;
    int8_t out[1] = {0};
    ta_conv_params p = unit_conv(b, m, s, 1);
    put_i32(b, &bias10, 1);
    p.in_h = p.in_w = 2;
    p.in_c = 1;
    p.out_h = p.out_w = 1;
    p.k_h = p.k_w = 3;
    p.stride_h = p.stride_w = 2;
    p.pad_top = p.pad_left = 1;
    p.weights = w;
    ta_conv2d(&p, in, out);
    CHECK_EQ_U("conv pad/stride/biais", (uint32_t)out[0], 14u);
}

static void test_depthwise(void)
{
    /* channels (3, 5), depthwise kernels (2, -1) -> (6, -5) */
    uint8_t b[16], m[16], s[16];
    const int8_t in[2] = {3, 5};
    const int8_t w[2] = {2, -1};
    int8_t out[2] = {0, 0};
    ta_conv_params p = unit_conv(b, m, s, 2);
    p.in_h = p.in_w = 1;
    p.in_c = 2;
    p.out_h = p.out_w = 1;
    p.k_h = p.k_w = 1;
    p.groups = 2;
    p.weights = w;
    ta_conv2d(&p, in, out);
    CHECK_EQ_U("depthwise canal 0", (uint32_t)out[0], 6u);
    CHECK_TRUE("depthwise canal 1 = -5", out[1] == -5);
}

static void test_gap_and_fc(void)
{
    /* sum(1, 2, 3, 4) = 10, x0.25 = 2.5 -> 3 ; 0.25 = 0.5 * 2^-1 -> m = 2^30, s = 32 */
    const int8_t in[4] = {1, 2, 3, 4};
    int8_t pooled[1] = {0};
    ta_global_avg_pool(2, 2, 1, 1073741824, 32, -127, 127, in, pooled);
    CHECK_EQ_U("moyenne globale", (uint32_t)pooled[0], 3u);

    /* x = (2, 3): class 0 (1, 1) + 1 = 6, x2 -> 12 ; class 1 (1, -1) + 0 = -1, x0.5 -> 0
     * x2 = 0.5 * 2^2 -> m = 2^30, s = 29 */
    uint8_t bias[8], mult[8], shift[8];
    const int32_t bv[2] = {1, 0}, mv[2] = {1073741824, M_HALF}, sv[2] = {29, 31};
    put_i32(bias, bv, 2);
    put_i32(mult, mv, 2);
    put_i32(shift, sv, 2);
    const int8_t x[2] = {2, 3};
    const int8_t w[4] = {1, 1, 1, -1};
    int32_t out[2] = {0, 0};
    ta_fc_int32(2, 2, bias, mult, shift, w, x, out);
    CHECK_TRUE("fc classe 0 = 12", out[0] == 12);
    CHECK_TRUE("fc classe 1 = 0", out[1] == 0);
}

static void test_crc32(void)
{
    /* standard check value of CRC-32/IEEE for "123456789" */
    const uint8_t msg[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    CHECK_EQ_U("crc32 valeur de controle", ta_crc32(msg, 9), 0xCBF43926u);
}

int main(void)
{
    test_requant();
    test_read_i32();
    test_conv_2x2();
    test_conv_pad_stride_bias();
    test_depthwise();
    test_gap_and_fc();
    test_crc32();
    TEST_SUMMARY();
}
