/*
 * Static arena and peak-RAM measurement.
 *
 * The whole point of this project is to report the peak RAM of each model as a
 * measured number, not as an estimate. Two mechanisms live here:
 *
 *  1. ta_arena: a fixed buffer handed out by offset, with guard bytes on both
 *     sides. If a kernel writes one byte past its tensor, the guard check
 *     catches it instead of silently corrupting a neighbour.
 *
 *  2. Painting: fill a buffer with a known byte, run the code, then scan for
 *     the highest byte that changed. That gives the real high-water mark of
 *     the buffer, independently of what the memory planner predicted.
 *     A kernel can legitimately write a byte equal to the paint value, which
 *     would hide it. ta_measure_peak() therefore runs twice with two different
 *     paint values and keeps the larger result: the same deterministic write
 *     cannot equal both values.
 *
 * Nothing in this file calls malloc.
 */
#ifndef TA_ARENA_H
#define TA_ARENA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Guard bytes placed before and after the usable region. */
#define TA_GUARD_BYTES 16u
#define TA_GUARD_VALUE 0xC3u

/* Two paint values whose bits differ everywhere (0xA5 ^ 0x5A == 0xFF). */
#define TA_PAINT_A 0xA5u
#define TA_PAINT_B 0x5Au

typedef enum {
    TA_OK = 0,
    TA_ERR_NULL = 1,
    TA_ERR_TOO_SMALL = 2,
    TA_ERR_OUT_OF_RANGE = 3,
    TA_ERR_GUARD = 4
} ta_status;

typedef struct {
    uint8_t *raw;      /* start of the caller's buffer (front guard lives here) */
    size_t raw_size;   /* full size of the caller's buffer */
    uint8_t *base;     /* first usable byte, after the front guard */
    size_t capacity;   /* usable bytes between the two guards */
} ta_arena;

/* Split `buffer` into front guard | usable region | back guard. */
ta_status ta_arena_init(ta_arena *arena, void *buffer, size_t size);

/* Pointer to [offset, offset + size) inside the usable region, or NULL if the
 * range does not fit. Offsets come from the memory planner. */
void *ta_arena_at(const ta_arena *arena, size_t offset, size_t size);

/* TA_OK if both guards are intact, TA_ERR_GUARD otherwise. */
ta_status ta_arena_check_guards(const ta_arena *arena);

/* Fill the usable region with `value` (guards untouched). */
void ta_arena_paint(ta_arena *arena, uint8_t value);

/* Fill n bytes with value. */
void ta_paint(void *buffer, size_t n, uint8_t value);

/* Number of bytes from the start of the buffer up to and including the highest
 * byte that differs from `value`. 0 if nothing changed. */
size_t ta_high_water(const void *buffer, size_t n, uint8_t value);

/* Run `fn(ctx)` twice on the arena, painted with TA_PAINT_A then TA_PAINT_B,
 * and return the larger high-water mark. Returns TA_ERR_GUARD through *status
 * if a guard was hit during either run. */
typedef void (*ta_workload_fn)(ta_arena *arena, void *ctx);
size_t ta_measure_peak(ta_arena *arena, ta_workload_fn fn, void *ctx, ta_status *status);

#ifdef __cplusplus
}
#endif

#endif /* TA_ARENA_H */
