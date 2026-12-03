/** @file
 * Optional Linux/glibc benchmark tracer, never linked to the crate.
 * Run the unprofiled worker with zero repeats, one timed HNF, two clock marks. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

extern void *__libc_malloc(size_t);
extern void *__libc_realloc(void *, size_t);
static unsigned allocations, resizes, marks;
static int enabled;

/** Count allocations during the timed call and delegate storage to glibc. */
void *malloc(size_t size) {
    allocations += enabled;
    return __libc_malloc(size);
}

/** Count resizes during the timed call and pass through to glibc. */
void *realloc(void *ptr, size_t size) {
    resizes += enabled;
    return __libc_realloc(ptr, size);
}

/** Enable counting between the first and second monotonic timestamps. */
int clock_gettime(clockid_t clock, struct timespec *time) {
    static int (*next)(clockid_t, struct timespec *);
    if (!next) next = dlsym(RTLD_NEXT, "clock_gettime");
    if (clock == CLOCK_MONOTONIC) enabled = ++marks == 1;
    return next(clock, time);
}

/** Print counter totals at process exit only when requested by the runner. */
__attribute__((destructor)) static void report(void) {
    if (getenv("ZZ_COUNT"))
        fprintf(stderr, "%u,%u,%u\n", marks, allocations, resizes);
}

/** Resolve a traced entry point in the FLINT shared object already loaded by the oracle. */
static void *flint_function(const char *name) {
    void *handle = dlopen(getenv("ZZ_FLINT_SO"), RTLD_LAZY | RTLD_NOLOAD);
    void *symbol = handle ? dlsym(handle, name) : NULL;
    if (!symbol) { fputs("Cannot trace loaded FLINT library\n", stderr); abort(); }
    return symbol;
}

/** Report classical HNF dispatch and call the original FLINT routine. */
void fmpz_mat_hnf_classical(void *h, const void *a) {
    fputs("classical\n", stderr);
    ((void (*)(void *, const void *))flint_function("fmpz_mat_hnf_classical"))(h, a);
}

/** Report Pernet–Stein dispatch and forward the random state to FLINT. */
void fmpz_mat_hnf_pernet_stein(void *h, const void *a, void *state) {
    fputs("pernet_stein\n", stderr);
    ((void (*)(void *, const void *, void *))flint_function("fmpz_mat_hnf_pernet_stein"))(h, a, state);
}
