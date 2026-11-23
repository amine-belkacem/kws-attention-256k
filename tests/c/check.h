/* Minimal self-checking test helpers: every failure prints what was obtained
 * and what was expected, and the test binary exits non-zero. */
#ifndef TA_TEST_CHECK_H
#define TA_TEST_CHECK_H

#include <stdio.h>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK_EQ_U(label, got, expected)                                          \
    do {                                                                          \
        unsigned long long g_ = (unsigned long long)(got);                        \
        unsigned long long e_ = (unsigned long long)(expected);                   \
        ++g_checks;                                                               \
        if (g_ != e_) {                                                           \
            ++g_failures;                                                         \
            printf("ECHEC %s : obtenu %llu, attendu %llu (%s:%d)\n", (label), g_, \
                   e_, __FILE__, __LINE__);                                       \
        }                                                                         \
    } while (0)

#define CHECK_TRUE(label, cond)                                             \
    do {                                                                    \
        ++g_checks;                                                         \
        if (!(cond)) {                                                      \
            ++g_failures;                                                   \
            printf("ECHEC %s : condition fausse (%s:%d)\n", (label), __FILE__, \
                   __LINE__);                                               \
        }                                                                   \
    } while (0)

#define TEST_SUMMARY()                                                            \
    do {                                                                          \
        printf("%d verifications, %d echec(s)\n", g_checks, g_failures);          \
        return g_failures == 0 ? 0 : 1;                                           \
    } while (0)

#endif /* TA_TEST_CHECK_H */
