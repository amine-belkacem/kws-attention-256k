#include "ta/model.h"

#include <string.h>

uint32_t ta_crc32(const uint8_t *data, size_t n)
{
    /* CRC-32 (IEEE, reflected, poly 0xEDB88320), bitwise: no table in RAM. */
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

static uint32_t rd_u32(const uint8_t *p, uint32_t i)
{
    return (uint32_t)ta_read_i32(p, i);
}

static uint32_t pad4(uint32_t n)
{
    return (n + 3u) & ~3u;
}

/* a * b, or 0 (an invalid size) when it would overflow 32 bits */
static uint32_t mul_or_zero(uint32_t a, uint32_t b)
{
    if (a != 0u && b > 0xFFFFFFFFu / a) {
        return 0u;
    }
    return a * b;
}

/* Bounds that keep every int32 accumulator in range: at most TA_MAX_TERMS
 * products of two int8 (each |q| <= 128, so < 2^14) plus a bias of magnitude
 * at most 2^30 gives |acc| < 2^16 * 2^14 + 2^30 = 2^31. */
#define TA_MAX_TERMS 65536u
#define TA_MAX_BIAS (1 << 30)

static int biases_ok(const uint8_t *bias, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        int32_t b = ta_read_i32(bias, i);
        if (b > TA_MAX_BIAS || b < -TA_MAX_BIAS) {
            return 0;
        }
    }
    return 1;
}

static int fits(uint32_t offset, uint32_t bytes, uint32_t arena)
{
    return bytes > 0u && offset <= arena && bytes <= arena - offset;
}

static ta_model_status parse_layer(const uint8_t *r, uint32_t rec_bytes, ta_layer *L,
                                   uint32_t *h, uint32_t *w, uint32_t *c)
{
    L->type = rd_u32(r, 0);
    L->in_offset = rd_u32(r, 2);
    L->out_offset = rd_u32(r, 3);
    L->in_bytes = mul_or_zero(mul_or_zero(*h, *w), *c);
    const uint8_t *f = r + 16; /* fields after the 4-word record header */

    if (L->type == TA_LAYER_CONV) {
        if (rec_bytes < 16u + 15u * 4u) {
            return TA_MODEL_ERR_LAYER;
        }
        ta_conv_params *p = &L->conv;
        p->in_h = rd_u32(f, 0);
        p->in_w = rd_u32(f, 1);
        p->in_c = rd_u32(f, 2);
        p->out_h = rd_u32(f, 3);
        p->out_w = rd_u32(f, 4);
        p->out_c = rd_u32(f, 5);
        p->k_h = rd_u32(f, 6);
        p->k_w = rd_u32(f, 7);
        p->stride_h = rd_u32(f, 8);
        p->stride_w = rd_u32(f, 9);
        p->pad_top = rd_u32(f, 10);
        p->pad_left = rd_u32(f, 11);
        p->groups = rd_u32(f, 12);
        p->act_min = ta_read_i32(f, 13);
        p->act_max = ta_read_i32(f, 14);
        if (p->in_h != *h || p->in_w != *w || p->in_c != *c) {
            return TA_MODEL_ERR_SHAPE;
        }
        if (p->groups == 0u || p->in_c % p->groups != 0u || p->out_c % p->groups != 0u ||
            p->out_c == 0u || p->k_h == 0u || p->k_w == 0u || p->stride_h == 0u || p->stride_w == 0u ||
            p->out_h == 0u || p->out_w == 0u || p->act_min > p->act_max || p->act_min < -128 ||
            p->act_max > 127 || p->pad_top >= p->k_h || p->pad_left >= p->k_w) {
            return TA_MODEL_ERR_SHAPE;
        }
        /* the last window must start inside the padded input */
        if ((uint64_t)(p->out_h - 1u) * p->stride_h > (uint64_t)p->in_h + p->pad_top - 1u ||
            (uint64_t)(p->out_w - 1u) * p->stride_w > (uint64_t)p->in_w + p->pad_left - 1u) {
            return TA_MODEL_ERR_SHAPE;
        }
        uint32_t n_w = mul_or_zero(mul_or_zero(mul_or_zero(p->out_c, p->k_h), p->k_w), p->in_c / p->groups);
        if (n_w == 0u || rec_bytes != 16u + 15u * 4u + 3u * 4u * p->out_c + pad4(n_w)) {
            return TA_MODEL_ERR_LAYER;
        }
        p->bias = f + 15u * 4u;
        p->mult = p->bias + 4u * p->out_c;
        p->shift = p->mult + 4u * p->out_c;
        p->weights = (const int8_t *)(p->shift + 4u * p->out_c);
        if (mul_or_zero(mul_or_zero(p->k_h, p->k_w), p->in_c / p->groups) > TA_MAX_TERMS ||
            !biases_ok(p->bias, p->out_c)) {
            return TA_MODEL_ERR_SHAPE;
        }
        for (uint32_t i = 0; i < p->out_c; ++i) {
            int32_t s = ta_read_i32(p->shift, i);
            if (s < 1 || s > 62 || ta_read_i32(p->mult, i) <= 0) {
                return TA_MODEL_ERR_SHAPE;
            }
        }
        *h = p->out_h;
        *w = p->out_w;
        *c = p->out_c;
        L->out_bytes = mul_or_zero(mul_or_zero(*h, *w), *c);
    } else if (L->type == TA_LAYER_GAP) {
        if (rec_bytes != 16u + 7u * 4u) {
            return TA_MODEL_ERR_LAYER;
        }
        L->h = rd_u32(f, 0);
        L->w = rd_u32(f, 1);
        L->c = rd_u32(f, 2);
        L->mult = ta_read_i32(f, 3);
        L->shift = ta_read_i32(f, 4);
        L->act_min = ta_read_i32(f, 5);
        L->act_max = ta_read_i32(f, 6);
        if (L->h != *h || L->w != *w || L->c != *c || L->shift < 1 || L->shift > 62 || L->mult <= 0 ||
            L->act_min > L->act_max || L->act_min < -128 || L->act_max > 127 ||
            mul_or_zero(L->h, L->w) > (1u << 24)) { /* 127 * 2^24 < 2^31: the sum fits */
            return TA_MODEL_ERR_SHAPE;
        }
        *h = 1u;
        *w = 1u;
        L->out_bytes = *c;
    } else if (L->type == TA_LAYER_FC) {
        if (rec_bytes < 16u + 2u * 4u) {
            return TA_MODEL_ERR_LAYER;
        }
        L->in_n = rd_u32(f, 0);
        L->out_n = rd_u32(f, 1);
        if (L->in_n != mul_or_zero(mul_or_zero(*h, *w), *c) || L->out_n == 0u) {
            return TA_MODEL_ERR_SHAPE;
        }
        uint32_t n_w = mul_or_zero(L->in_n, L->out_n);
        if (n_w == 0u || rec_bytes != 16u + 2u * 4u + 3u * 4u * L->out_n + pad4(n_w)) {
            return TA_MODEL_ERR_LAYER;
        }
        L->bias = f + 8u;
        L->mults = L->bias + 4u * L->out_n;
        L->shifts = L->mults + 4u * L->out_n;
        L->weights = (const int8_t *)(L->shifts + 4u * L->out_n);
        if (L->in_n > TA_MAX_TERMS || !biases_ok(L->bias, L->out_n)) {
            return TA_MODEL_ERR_SHAPE;
        }
        for (uint32_t i = 0; i < L->out_n; ++i) {
            int32_t s = ta_read_i32(L->shifts, i);
            if (s < 1 || s > 62 || ta_read_i32(L->mults, i) <= 0) {
                return TA_MODEL_ERR_SHAPE;
            }
        }
        *h = 1u;
        *w = 1u;
        *c = L->out_n;
        L->out_bytes = mul_or_zero(4u, L->out_n);
    } else {
        return TA_MODEL_ERR_LAYER;
    }
    return TA_MODEL_OK;
}

ta_model_status ta_model_parse(const uint8_t *blob, size_t size, ta_model *m)
{
    if (blob == NULL || m == NULL) {
        return TA_MODEL_ERR_NULL;
    }
    memset(m, 0, sizeof *m);
    if (size < TA_HEADER_BYTES) {
        return TA_MODEL_ERR_TRUNCATED;
    }
    if (rd_u32(blob, 0) != TA_MAGIC) {
        return TA_MODEL_ERR_MAGIC;
    }
    if (rd_u32(blob, 1) != TA_VERSION || rd_u32(blob, 2) != TA_HEADER_BYTES) {
        return TA_MODEL_ERR_VERSION;
    }
    const uint32_t payload_bytes = rd_u32(blob, 11);
    if (payload_bytes != size - TA_HEADER_BYTES) {
        return TA_MODEL_ERR_TRUNCATED;
    }
    const uint8_t *payload = blob + TA_HEADER_BYTES;
    if (ta_crc32(payload, payload_bytes) != rd_u32(blob, 12)) {
        return TA_MODEL_ERR_CRC;
    }
    m->n_layers = rd_u32(blob, 3);
    m->arena_bytes = rd_u32(blob, 4);
    m->in_h = rd_u32(blob, 5);
    m->in_w = rd_u32(blob, 6);
    m->in_c = rd_u32(blob, 7);
    m->n_classes = rd_u32(blob, 8);
    m->input_offset = rd_u32(blob, 9);
    m->output_offset = rd_u32(blob, 10);
    if (m->n_layers == 0u || m->n_layers > TA_MAX_LAYERS) {
        return TA_MODEL_ERR_LAYER;
    }

    uint32_t h = m->in_h, w = m->in_w, c = m->in_c;
    uint32_t pos = 0;
    for (uint32_t k = 0; k < m->n_layers; ++k) {
        if (payload_bytes - pos < 16u) {
            return TA_MODEL_ERR_TRUNCATED;
        }
        const uint32_t rec_bytes = rd_u32(payload + pos, 1);
        if (rec_bytes < 16u || rec_bytes % 4u != 0u || rec_bytes > payload_bytes - pos) {
            return TA_MODEL_ERR_LAYER;
        }
        ta_layer *L = &m->layers[k];
        ta_model_status st = parse_layer(payload + pos, rec_bytes, L, &h, &w, &c);
        if (st != TA_MODEL_OK) {
            return st;
        }
        if (!fits(L->in_offset, L->in_bytes, m->arena_bytes) ||
            !fits(L->out_offset, L->out_bytes, m->arena_bytes)) {
            return TA_MODEL_ERR_PLAN;
        }
        /* each layer reads what the previous one wrote */
        if (k == 0u ? L->in_offset != m->input_offset : L->in_offset != m->layers[k - 1u].out_offset) {
            return TA_MODEL_ERR_PLAN;
        }
        pos += rec_bytes;
    }
    if (pos != payload_bytes) {
        return TA_MODEL_ERR_LAYER;
    }
    const ta_layer *last = &m->layers[m->n_layers - 1u];
    if (last->type != TA_LAYER_FC || c != m->n_classes || last->out_offset != m->output_offset ||
        last->out_offset % 4u != 0u) {
        return TA_MODEL_ERR_SHAPE;
    }
    return TA_MODEL_OK;
}

ta_model_status ta_model_run(const ta_model *m, ta_arena *arena, const int8_t *input, int32_t *logits)
{
    if (m == NULL || arena == NULL || input == NULL || logits == NULL) {
        return TA_MODEL_ERR_NULL;
    }
    if (arena->capacity < m->arena_bytes) {
        return TA_MODEL_ERR_ARENA;
    }
    int8_t *in0 = ta_arena_at(arena, m->input_offset, m->layers[0].in_bytes);
    memcpy(in0, input, m->layers[0].in_bytes);

    for (uint32_t k = 0; k < m->n_layers; ++k) {
        const ta_layer *L = &m->layers[k];
        /* offsets were checked against the plan at parse time */
        const int8_t *src = ta_arena_at(arena, L->in_offset, L->in_bytes);
        void *dst = ta_arena_at(arena, L->out_offset, L->out_bytes);
        if (L->type == TA_LAYER_CONV) {
            ta_conv2d(&L->conv, src, dst);
        } else if (L->type == TA_LAYER_GAP) {
            ta_global_avg_pool(L->h, L->w, L->c, L->mult, L->shift, L->act_min, L->act_max, src, dst);
        } else {
            ta_fc_int32(L->in_n, L->out_n, L->bias, L->mults, L->shifts, L->weights, src, dst);
        }
    }
    /* the logits sit at a 4-aligned offset of a byte arena: copy, don't cast */
    memcpy(logits, ta_arena_at(arena, m->output_offset, 4u * m->n_classes), 4u * m->n_classes);
    return TA_MODEL_OK;
}

const char *ta_model_status_str(ta_model_status s)
{
    switch (s) {
    case TA_MODEL_OK: return "ok";
    case TA_MODEL_ERR_NULL: return "null pointer";
    case TA_MODEL_ERR_TRUNCATED: return "truncated blob";
    case TA_MODEL_ERR_MAGIC: return "bad magic";
    case TA_MODEL_ERR_VERSION: return "unsupported version";
    case TA_MODEL_ERR_CRC: return "CRC mismatch";
    case TA_MODEL_ERR_LAYER: return "bad layer record";
    case TA_MODEL_ERR_SHAPE: return "inconsistent shapes or parameters";
    case TA_MODEL_ERR_PLAN: return "tensor outside the planned arena";
    case TA_MODEL_ERR_ARENA: return "arena smaller than the plan";
    }
    return "unknown";
}
