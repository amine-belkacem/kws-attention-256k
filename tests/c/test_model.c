/*
 * End-to-end test against golden vectors from scripts/gen_golden.py:
 *   - every int32 logit equals the NumPy reference, bit for bit;
 *   - the measured arena peak equals the planner's prediction, to the byte;
 *   - damaged or inconsistent blobs are rejected, never run.
 *
 *   test_model GOLDEN_DIR
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "check.h"
#include "ta/arena.h"
#include "ta/model.h"

#define ARENA_CAPACITY (256u * 1024u)
static uint8_t g_buf[ARENA_CAPACITY + 2u * TA_GUARD_BYTES];

static uint8_t *load(const char *dir, const char *name, size_t *size)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        printf("ECHEC fichier introuvable : %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)n + 1u);
    if (buf == NULL || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        printf("ECHEC lecture : %s\n", path);
        exit(1);
    }
    fclose(f);
    *size = (size_t)n;
    return buf;
}

typedef struct {
    const ta_model *model;
    const int8_t *input;
    int32_t *logits;
} ctx_t;

static void workload(ta_arena *arena, void *p)
{
    ctx_t *c = p;
    (void)ta_model_run(c->model, arena, c->input, c->logits);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        printf("usage: test_model GOLDEN_DIR\n");
        return 2;
    }
    size_t blob_n, in_n, exp_n, meta_n;
    uint8_t *blob = load(argv[1], "model.tam", &blob_n);
    uint8_t *inputs = load(argv[1], "inputs.bin", &in_n);
    uint8_t *expected = load(argv[1], "expected.bin", &exp_n);
    uint8_t *meta = load(argv[1], "meta.txt", &meta_n);
    meta[meta_n] = 0;
    unsigned count = 0, classes = 0, planned = 0;
    if (sscanf((const char *)meta, "%u %u %u", &count, &classes, &planned) != 3) {
        printf("ECHEC meta.txt illisible\n");
        return 1;
    }

    static ta_model model;
    ta_model_status st = ta_model_parse(blob, blob_n, &model);
    CHECK_EQ_U("lecture du modele", st, TA_MODEL_OK);
    if (st != TA_MODEL_OK) {
        TEST_SUMMARY();
    }
    CHECK_EQ_U("pic prevu dans l'en-tete", model.arena_bytes, planned);
    CHECK_EQ_U("nombre de classes", model.n_classes, classes);
    const size_t in_bytes = (size_t)model.in_h * model.in_w * model.in_c;
    CHECK_EQ_U("taille des entrees", in_n, count * in_bytes);
    CHECK_EQ_U("taille des sorties", exp_n, (size_t)count * classes * 4u);

    ta_arena arena;
    ta_arena_init(&arena, g_buf, sizeof g_buf);
    int32_t logits[64];
    for (unsigned i = 0; i < count; ++i) {
        st = ta_model_run(&model, &arena, (const int8_t *)inputs + i * in_bytes, logits);
        CHECK_EQ_U("execution", st, TA_MODEL_OK);
        for (unsigned k = 0; k < classes; ++k) {
            int32_t want;
            memcpy(&want, expected + 4u * (i * classes + k), 4); /* golden file is little-endian */
            if (logits[k] != want) {
                printf("ECHEC entree %u logit %u : obtenu %ld, attendu %ld\n", i, k, (long)logits[k], (long)want);
                ++g_failures;
            }
            ++g_checks;
        }
    }

    /* measured peak == planned peak, to the byte */
    ctx_t ctx = {&model, (const int8_t *)inputs, logits};
    ta_status gs;
    size_t peak = ta_measure_peak(&arena, workload, &ctx, &gs);
    CHECK_EQ_U("pic mesure = pic prevu", peak, planned);
    CHECK_EQ_U("gardes intactes", gs, TA_OK);

    /* an arena smaller than the plan is refused before anything runs */
    ta_arena small;
    ta_arena_init(&small, g_buf, planned - 1u + 2u * TA_GUARD_BYTES);
    CHECK_EQ_U("arene trop petite refusee", ta_model_run(&model, &small, (const int8_t *)inputs, logits),
               TA_MODEL_ERR_ARENA);

    /* damaged blobs */
    static ta_model tmp;
    uint8_t *bad = malloc(blob_n);
    memcpy(bad, blob, blob_n);
    bad[blob_n / 2] ^= 0x01u;
    CHECK_EQ_U("un bit change -> CRC", ta_model_parse(bad, blob_n, &tmp), TA_MODEL_ERR_CRC);
    CHECK_EQ_U("fichier tronque", ta_model_parse(blob, blob_n - 4u, &tmp), TA_MODEL_ERR_TRUNCATED);
    memcpy(bad, blob, blob_n);
    bad[0] ^= 0xFFu;
    CHECK_EQ_U("mauvais magic", ta_model_parse(bad, blob_n, &tmp), TA_MODEL_ERR_MAGIC);
    memcpy(bad, blob, blob_n);
    bad[4 * 4] = 0x10; /* planned arena (word 4) rewritten to 16 bytes: header is outside the CRC */
    bad[4 * 4 + 1] = bad[4 * 4 + 2] = bad[4 * 4 + 3] = 0;
    CHECK_EQ_U("plan incoherent refuse", ta_model_parse(bad, blob_n, &tmp), TA_MODEL_ERR_PLAN);
    CHECK_EQ_U("pointeur nul", ta_model_parse(NULL, blob_n, &tmp), TA_MODEL_ERR_NULL);

    free(bad);
    free(blob);
    free(inputs);
    free(expected);
    free(meta);
    TEST_SUMMARY();
}
