/*
 * Model blob (written by tools/kwsatt/blob.py) and the engine that runs it.
 *
 * The blob holds the weights and the memory plan: each layer record says at
 * which arena offset its input and output live. Parsing validates everything
 * (magic, version, CRC-32, shapes chaining from layer to layer, every tensor
 * inside the planned arena) so that running a model can't read or write out of
 * bounds, whatever the file contains. Nothing here allocates memory: the blob
 * stays where it is (flash on a microcontroller) and the model struct only
 * keeps pointers into it.
 */
#ifndef TA_MODEL_H
#define TA_MODEL_H

#include <stddef.h>
#include <stdint.h>

#include "ta/arena.h"
#include "ta/kernels.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TA_MAGIC 0x314D4154u /* "TAM1" */
#define TA_VERSION 1u
#define TA_HEADER_BYTES 52u
#define TA_MAX_LAYERS 32u

enum { TA_LAYER_CONV = 1, TA_LAYER_GAP = 2, TA_LAYER_FC = 3 };

typedef enum {
    TA_MODEL_OK = 0,
    TA_MODEL_ERR_NULL,
    TA_MODEL_ERR_TRUNCATED,
    TA_MODEL_ERR_MAGIC,
    TA_MODEL_ERR_VERSION,
    TA_MODEL_ERR_CRC,
    TA_MODEL_ERR_LAYER,     /* unknown type, bad record size or too many layers */
    TA_MODEL_ERR_SHAPE,     /* shapes do not chain, or invalid parameters */
    TA_MODEL_ERR_PLAN,      /* a tensor falls outside the planned arena */
    TA_MODEL_ERR_ARENA      /* the arena given to run() is smaller than the plan */
} ta_model_status;

typedef struct {
    uint32_t type;
    uint32_t in_offset, out_offset;
    uint32_t in_bytes, out_bytes;
    ta_conv_params conv;           /* TA_LAYER_CONV */
    uint32_t h, w, c;              /* TA_LAYER_GAP: input shape */
    int32_t mult, shift, act_min, act_max;
    uint32_t in_n, out_n;          /* TA_LAYER_FC */
    const uint8_t *bias, *mults, *shifts;
    const int8_t *weights;
} ta_layer;

typedef struct {
    uint32_t n_layers;
    uint32_t arena_bytes;          /* planned peak */
    uint32_t in_h, in_w, in_c, n_classes;
    uint32_t input_offset, output_offset;
    ta_layer layers[TA_MAX_LAYERS];
} ta_model;

uint32_t ta_crc32(const uint8_t *data, size_t n);

ta_model_status ta_model_parse(const uint8_t *blob, size_t size, ta_model *model);

/* Copy `input` (in_h * in_w * in_c int8) into the arena, run every layer and
 * copy the n_classes int32 logits to `logits`. */
ta_model_status ta_model_run(const ta_model *model, ta_arena *arena, const int8_t *input,
                             int32_t *logits);

const char *ta_model_status_str(ta_model_status s);

#ifdef __cplusplus
}
#endif

#endif /* TA_MODEL_H */
