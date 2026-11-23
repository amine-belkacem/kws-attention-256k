#include "ta/arena.h"

#include <string.h>

ta_status ta_arena_init(ta_arena *arena, void *buffer, size_t size)
{
    if (arena == NULL || buffer == NULL) {
        return TA_ERR_NULL;
    }
    /* Need both guards plus at least one usable byte. */
    if (size <= 2u * TA_GUARD_BYTES) {
        return TA_ERR_TOO_SMALL;
    }
    arena->raw = (uint8_t *)buffer;
    arena->raw_size = size;
    arena->base = arena->raw + TA_GUARD_BYTES;
    arena->capacity = size - 2u * TA_GUARD_BYTES;

    memset(arena->raw, TA_GUARD_VALUE, TA_GUARD_BYTES);
    memset(arena->base + arena->capacity, TA_GUARD_VALUE, TA_GUARD_BYTES);
    return TA_OK;
}

void *ta_arena_at(const ta_arena *arena, size_t offset, size_t size)
{
    if (arena == NULL || arena->base == NULL) {
        return NULL;
    }
    /* Written as two comparisons so offset + size cannot overflow. */
    if (offset > arena->capacity || size > arena->capacity - offset) {
        return NULL;
    }
    return arena->base + offset;
}

ta_status ta_arena_check_guards(const ta_arena *arena)
{
    if (arena == NULL || arena->base == NULL) {
        return TA_ERR_NULL;
    }
    const uint8_t *back = arena->base + arena->capacity;
    for (size_t i = 0; i < TA_GUARD_BYTES; ++i) {
        if (arena->raw[i] != TA_GUARD_VALUE || back[i] != TA_GUARD_VALUE) {
            return TA_ERR_GUARD;
        }
    }
    return TA_OK;
}

void ta_paint(void *buffer, size_t n, uint8_t value)
{
    if (buffer != NULL && n > 0u) {
        memset(buffer, value, n);
    }
}

void ta_arena_paint(ta_arena *arena, uint8_t value)
{
    if (arena != NULL) {
        ta_paint(arena->base, arena->capacity, value);
    }
}

size_t ta_high_water(const void *buffer, size_t n, uint8_t value)
{
    if (buffer == NULL) {
        return 0u;
    }
    const uint8_t *bytes = (const uint8_t *)buffer;
    /* Scan from the top: the first changed byte found is the highest one. */
    for (size_t i = n; i > 0u; --i) {
        if (bytes[i - 1u] != value) {
            return i;
        }
    }
    return 0u;
}

size_t ta_measure_peak(ta_arena *arena, ta_workload_fn fn, void *ctx, ta_status *status)
{
    static const uint8_t paints[2] = {TA_PAINT_A, TA_PAINT_B};
    size_t peak = 0u;
    ta_status result = TA_OK;

    if (arena == NULL || fn == NULL) {
        result = TA_ERR_NULL;
    } else {
        for (size_t k = 0; k < 2u; ++k) {
            ta_arena_paint(arena, paints[k]);
            fn(arena, ctx);
            if (ta_arena_check_guards(arena) != TA_OK) {
                result = TA_ERR_GUARD;
            }
            size_t hw = ta_high_water(arena->base, arena->capacity, paints[k]);
            if (hw > peak) {
                peak = hw;
            }
        }
    }
    if (status != NULL) {
        *status = result;
    }
    return peak;
}
