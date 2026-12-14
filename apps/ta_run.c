/*
 * ta_run: run a model blob on a batch of int8 inputs.
 *
 *   ta_run MODEL.tam INPUTS.bin LOGITS.bin [--measure]
 *
 * INPUTS.bin holds N inputs of in_h * in_w * in_c int8 each, back to back.
 * LOGITS.bin receives N * n_classes int32 (little-endian on the usual hosts).
 * --measure also runs the first input with the arena painted twice (0xA5 then
 * 0x5A) and prints the planned and the measured peak.
 *
 * This is the PC/Pi harness; it uses stdio and a large static buffer. The
 * runtime itself (runtime/) has neither.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ta/arena.h"
#include "ta/model.h"

#define ARENA_CAPACITY (512u * 1024u) /* larger than any plan, so overruns show up */
#define MAX_FILE (256ul * 1024ul * 1024ul) /* sanity cap; buffers are sized to the file */

static uint8_t g_arena_buf[ARENA_CAPACITY + 2u * TA_GUARD_BYTES];

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    long len = -1;
    if (fseek(f, 0, SEEK_END) == 0) {
        len = ftell(f);
    }
    if (len < 0 || (unsigned long)len > MAX_FILE || fseek(f, 0, SEEK_SET) != 0) {
        fprintf(stderr, "%s: %s\n", path, len < 0 ? "cannot get size" : "file too large");
        fclose(f);
        return NULL;
    }
    const size_t want = (size_t)len;
    uint8_t *buf = malloc(want > 0 ? want : 1u);
    size_t n = buf ? fread(buf, 1, want, f) : 0;
    fclose(f);
    if (buf == NULL || n != want) {
        fprintf(stderr, "%s: %s\n", path, buf ? "short read" : "out of memory");
        free(buf);
        return NULL;
    }
    *size = n;
    return buf;
}

typedef struct {
    const ta_model *model;
    const int8_t *input;
    int32_t *logits;
    ta_model_status status;
} run_ctx;

static void run_once(ta_arena *arena, void *ctx)
{
    run_ctx *c = ctx;
    c->status = ta_model_run(c->model, arena, c->input, c->logits);
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 5 || (argc == 5 && strcmp(argv[4], "--measure") != 0)) {
        fprintf(stderr, "usage: %s MODEL.tam INPUTS.bin LOGITS.bin [--measure]\n", argv[0]);
        return 2;
    }
    size_t blob_size = 0, in_size = 0;
    uint8_t *blob = read_file(argv[1], &blob_size);
    uint8_t *inputs = blob ? read_file(argv[2], &in_size) : NULL;
    if (blob == NULL || inputs == NULL) {
        free(blob);
        free(inputs);
        return 1;
    }

    static ta_model model; /* large struct: keep it off the stack */
    ta_model_status st = ta_model_parse(blob, blob_size, &model);
    if (st != TA_MODEL_OK) {
        fprintf(stderr, "model: %s\n", ta_model_status_str(st));
        return 1;
    }
    const size_t in_bytes = (size_t)model.in_h * model.in_w * model.in_c;
    if (in_size == 0 || in_size % in_bytes != 0) {
        fprintf(stderr, "inputs: %zu bytes is not a multiple of %zu\n", in_size, in_bytes);
        return 1;
    }
    const size_t n = in_size / in_bytes;

    ta_arena arena;
    if (ta_arena_init(&arena, g_arena_buf, sizeof g_arena_buf) != TA_OK) {
        return 1;
    }
    int32_t *logits = malloc(n * model.n_classes * sizeof(int32_t));
    if (logits == NULL) {
        return 1;
    }
    for (size_t i = 0; i < n; ++i) {
        st = ta_model_run(&model, &arena, (const int8_t *)inputs + i * in_bytes, logits + i * model.n_classes);
        if (st != TA_MODEL_OK || ta_arena_check_guards(&arena) != TA_OK) {
            fprintf(stderr, "run %zu: %s\n", i, st != TA_MODEL_OK ? ta_model_status_str(st) : "guard hit");
            return 1;
        }
    }

    FILE *out = fopen(argv[3], "wb");
    if (out == NULL || fwrite(logits, sizeof(int32_t), n * model.n_classes, out) != n * model.n_classes) {
        fprintf(stderr, "cannot write %s\n", argv[3]);
        return 1;
    }
    fclose(out);

    if (argc == 5) {
        run_ctx ctx = {&model, (const int8_t *)inputs, logits, TA_MODEL_OK};
        ta_status gs;
        size_t peak = ta_measure_peak(&arena, run_once, &ctx, &gs);
        printf("planned_peak_bytes %u\nmeasured_peak_bytes %zu\nguards %s\n", model.arena_bytes, peak,
               gs == TA_OK && ctx.status == TA_MODEL_OK ? "ok" : "HIT");
    }
    printf("ran %zu inputs\n", n);
    free(logits);
    free(inputs);
    free(blob);
    return 0;
}
