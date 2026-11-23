/*
 * Arena and painting tests. Every expected value is worked out by hand in the
 * comment next to it, so a reviewer can check it without running anything.
 */
#include <stdint.h>
#include <string.h>

#include "check.h"
#include "ta/arena.h"

/* ---- workloads used by ta_measure_peak ---------------------------------- */

/* Writes 0x00 at offset 3 and 0xA5 at offset 9. With paint A (0xA5) the byte
 * at offset 9 looks untouched, so a single-paint measurement would say 4.
 * Paint B (0x5A) sees it, so the dual measurement must say 10. */
static void workload_hidden_write(ta_arena *arena, void *ctx)
{
    (void)ctx;
    uint8_t *p3 = ta_arena_at(arena, 3, 1);
    uint8_t *p9 = ta_arena_at(arena, 9, 1);
    *p3 = 0x00u;
    *p9 = TA_PAINT_A;
}

/* Writes one byte just past the usable region, into the back guard. The write
 * stays inside the caller's buffer, so it is a logic error the guard must
 * report, not a real out-of-bounds access. */
static void workload_overflow(ta_arena *arena, void *ctx)
{
    (void)ctx;
    arena->base[arena->capacity] = 0x00u;
}

static void workload_nothing(ta_arena *arena, void *ctx)
{
    (void)arena;
    (void)ctx;
}

/* Fills a tensor of `*(size_t *)ctx` bytes starting at offset 0 with a ramp. */
static void workload_fill(ta_arena *arena, void *ctx)
{
    size_t n = *(const size_t *)ctx;
    uint8_t *t = ta_arena_at(arena, 0, n);
    for (size_t i = 0; i < n; ++i) {
        t[i] = (uint8_t)i;
    }
}

/* ---- tests -------------------------------------------------------------- */

static void test_init(void)
{
    uint8_t buf[64];
    ta_arena a;

    /* 64 bytes - 2 guards x 16 bytes = 32 usable bytes. */
    CHECK_EQ_U("init 64 octets : statut", ta_arena_init(&a, buf, sizeof buf), TA_OK);
    CHECK_EQ_U("init 64 octets : capacite", a.capacity, 32u);
    CHECK_TRUE("init : base apres la garde avant", a.base == buf + 16);
    CHECK_EQ_U("init : gardes intactes", ta_arena_check_guards(&a), TA_OK);

    /* 32 bytes = exactly the two guards, no usable byte left. */
    CHECK_EQ_U("init 32 octets : trop petit", ta_arena_init(&a, buf, 32), TA_ERR_TOO_SMALL);
    CHECK_EQ_U("init 33 octets : 1 octet utile", ta_arena_init(&a, buf, 33), TA_OK);
    CHECK_EQ_U("init 33 octets : capacite", a.capacity, 1u);
    CHECK_EQ_U("init NULL", ta_arena_init(&a, NULL, 64), TA_ERR_NULL);
}

static void test_at(void)
{
    uint8_t buf[64];
    ta_arena a;
    ta_arena_init(&a, buf, sizeof buf); /* capacity 32 */

    CHECK_TRUE("at(0,32) tient pile", ta_arena_at(&a, 0, 32) == buf + 16);
    CHECK_TRUE("at(30,2) tient", ta_arena_at(&a, 30, 2) == buf + 46);
    CHECK_TRUE("at(30,3) deborde de 1", ta_arena_at(&a, 30, 3) == NULL);
    CHECK_TRUE("at(32,0) fin vide autorisee", ta_arena_at(&a, 32, 0) == buf + 48);
    CHECK_TRUE("at(33,0) hors arene", ta_arena_at(&a, 33, 0) == NULL);
    /* offset + size would wrap around to a small number without the
     * two-comparison test in ta_arena_at. */
    CHECK_TRUE("at(SIZE_MAX,1) pas de debordement d'entier",
               ta_arena_at(&a, SIZE_MAX, 1) == NULL);
    CHECK_TRUE("at(1,SIZE_MAX) pas de debordement d'entier",
               ta_arena_at(&a, 1, SIZE_MAX) == NULL);
}

static void test_high_water(void)
{
    uint8_t buf[10];

    ta_paint(buf, sizeof buf, TA_PAINT_A);
    CHECK_EQ_U("high water : rien ecrit", ta_high_water(buf, sizeof buf, TA_PAINT_A), 0u);

    buf[0] = 0x00u; /* highest changed byte is index 0 -> 1 byte used */
    CHECK_EQ_U("high water : octet 0", ta_high_water(buf, sizeof buf, TA_PAINT_A), 1u);

    buf[6] = 0x00u; /* highest changed byte is index 6 -> 7 bytes */
    CHECK_EQ_U("high water : octet 6", ta_high_water(buf, sizeof buf, TA_PAINT_A), 7u);

    buf[9] = 0x01u; /* last byte -> 10 */
    CHECK_EQ_U("high water : dernier octet", ta_high_water(buf, sizeof buf, TA_PAINT_A), 10u);
}

static void test_measure_peak(void)
{
    uint8_t buf[2u * TA_GUARD_BYTES + 100u];
    ta_arena a;
    ta_status st;
    ta_arena_init(&a, buf, sizeof buf); /* capacity 100 */

    /* Single paint A alone would give 4 (offset 3 + 1). Paint B sees the
     * 0xA5 written at offset 9 -> 9 + 1 = 10. The maximum is 10. */
    CHECK_EQ_U("pic : ecriture cachee par la peinture A",
               ta_measure_peak(&a, workload_hidden_write, NULL, &st), 10u);
    CHECK_EQ_U("pic : statut ecriture cachee", st, TA_OK);

    CHECK_EQ_U("pic : rien", ta_measure_peak(&a, workload_nothing, NULL, &st), 0u);

    /* Ramp of 64 bytes: values 0..63. Byte 63 holds 63 = 0x3F, which is
     * neither 0xA5 nor 0x5A, so both runs see 64. */
    size_t n = 64u;
    CHECK_EQ_U("pic : tenseur de 64 octets", ta_measure_peak(&a, workload_fill, &n, &st), 64u);

    (void)ta_measure_peak(&a, workload_overflow, NULL, &st);
    CHECK_EQ_U("pic : debordement detecte par la garde", st, TA_ERR_GUARD);

    CHECK_EQ_U("pic : fonction NULL", ta_measure_peak(&a, NULL, NULL, &st), 0u);
    CHECK_EQ_U("pic : statut fonction NULL", st, TA_ERR_NULL);
}

static void test_paint_keeps_guards(void)
{
    uint8_t buf[64];
    ta_arena a;
    ta_arena_init(&a, buf, sizeof buf);
    ta_arena_paint(&a, TA_PAINT_B);
    CHECK_EQ_U("peinture : gardes intactes", ta_arena_check_guards(&a), TA_OK);
    CHECK_EQ_U("peinture : premier octet utile", buf[16], TA_PAINT_B);
    CHECK_EQ_U("peinture : dernier octet utile", buf[47], TA_PAINT_B);
    CHECK_EQ_U("peinture : garde avant", buf[15], TA_GUARD_VALUE);
    CHECK_EQ_U("peinture : garde arriere", buf[48], TA_GUARD_VALUE);
}

int main(void)
{
    test_init();
    test_at();
    test_high_water();
    test_measure_peak();
    test_paint_keeps_guards();
    TEST_SUMMARY();
}
