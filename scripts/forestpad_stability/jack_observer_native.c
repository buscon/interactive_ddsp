/* Native JACK shutdown callback and POSIX async-signal-safe latch. */
#include <errno.h>
#include <semaphore.h>
#include <stdlib.h>

void *forestpad_latch_new(void) {
    sem_t *sem = malloc(sizeof(*sem));
    if (!sem) return NULL;
    if (sem_init(sem, 0, 0) != 0) {
        free(sem);
        return NULL;
    }
    return sem;
}

void forestpad_shutdown_callback(void *arg) {
    int saved_errno = errno;
    (void)sem_post((sem_t *)arg);
    errno = saved_errno;
}

int forestpad_latch_take(void *arg) {
    if (sem_trywait((sem_t *)arg) == 0) return 1;
    return errno == EAGAIN ? 0 : -1;
}

int forestpad_latch_free(void *arg) {
    if (sem_destroy((sem_t *)arg) != 0) return -1;
    free(arg);
    return 0;
}
