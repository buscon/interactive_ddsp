#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

extern char **environ;

static void dump(const char *path, int status) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(3); }
    printf("%s\n", path);
    char *line = NULL;
    size_t n = 0;
    while (getline(&line, &n, f) >= 0) {
        if (!status || !strncmp(line, "Cap", 3) || !strncmp(line, "Uid:", 4)
            || !strncmp(line, "Gid:", 4) || !strncmp(line, "Groups:", 7)
            || !strncmp(line, "NoNewPrivs:", 11) || !strncmp(line, "Seccomp", 7))
            fputs(line, stdout);
    }
    if (!feof(f)) exit(3);
    free(line);
    fclose(f);
}

static void link_info(const char *path) {
    char target[512];
    ssize_t n = readlink(path, target, sizeof target);
    if (n < 0 || n == sizeof target) exit(3);
    printf("%s %.*s\n", path, (int)n, target);
}

static void opened(const char *what, int fd) {
    printf("%s fd=%d errno=%d\n", what, fd, fd < 0 ? errno : 0);
    if (fd >= 0) close(fd);
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc != 2) return 3;
    if (!strcmp(argv[1], "timeout")) {
        pid_t child = fork();
        if (child < 0) return 3;
        puts(child ? "parent" : "descendant");
        sleep(3);
        return 4;
    }
    dump("/proc/self/status", 1);
    dump("/proc/self/uid_map", 0);
    dump("/proc/self/gid_map", 0);
    const char *names[] = {"user", "mnt", "pid", "ipc", "net", "uts", "cgroup", NULL};
    char path[128];
    for (int i = 0; names[i]; ++i) {
        snprintf(path, sizeof path, "/proc/self/ns/%s", names[i]);
        link_info(path);
    }
    printf("pid=%d groups=%d\n", getpid(), getgroups(0, NULL));
    int count = 0;
    while (environ[count]) {
        puts(!strcmp(environ[count], "PWD=/") ? "PWD=/" : "unexpected variable");
        count++;
    }
    printf("env_count=%d\n", count);
    for (int i = 0; i < 64; ++i) {
        if (fcntl(i, F_GETFD) < 0) continue;
        snprintf(path, sizeof path, "/proc/self/fd/%d", i);
        link_info(path);
    }
    dump("/proc/self/mountinfo", 0);
    dump("/proc/net/dev", 0);
    dump("/proc/net/route", 0);
    dump("/proc/net/ipv6_route", 0);
    opened("inet", socket(AF_INET, SOCK_STREAM, 0));
    opened("inet6", socket(AF_INET6, SOCK_STREAM, 0));
    opened("unix", socket(AF_UNIX, SOCK_STREAM, 0));
    int pair[2];
    if (!socketpair(AF_UNIX, SOCK_STREAM, 0, pair)) return 3;
    printf("socketpair errno=%d\n", errno);
    opened("dev", open("/dev", O_DIRECTORY | O_RDONLY));
    opened("run", open("/run", O_DIRECTORY | O_RDONLY));
    int fd = open("/input", O_RDONLY | O_NOFOLLOW);
    if (fd < 0 || read(fd, path, sizeof path) != 10 || memcmp(path, "synthetic\n", 10)) return 3;
    close(fd);
    puts("input matched");
    opened("input write", open("/input", O_WRONLY));
    opened("root create", open("/new", O_CREAT | O_EXCL | O_WRONLY, 0600));
    struct rlimit size = {65536, 65536};
    if (setrlimit(RLIMIT_FSIZE, &size) || signal(SIGXFSZ, SIG_IGN) == SIG_ERR) return 3;
    dump("/proc/self/limits", 0);
    void *p = mmap(NULL, 134217728, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    printf("reserve 128MiB errno=%d\n", p == MAP_FAILED ? errno : 0);
    static char data[65536];
    for (int i = 0; i < 3; ++i) {
        snprintf(path, sizeof path, "/scratch/%d", i);
        fd = open(path, O_CREAT | O_EXCL | O_WRONLY, 0600);
        if (fd < 0) return 3;
        ssize_t n = write(fd, data, sizeof data);
        printf("%s wrote=%zd errno=%d\n", path, n, n < 0 ? errno : 0);
        if (!i && write(fd, data, 1) < 0) printf("extra byte errno=%d\n", errno);
        close(fd);
    }
    struct rlimit zero = {0, 0};
    if (setrlimit(RLIMIT_NPROC, &zero)) return 3;
    pid_t child = fork();
    if (!child) _exit(4);
    if (child > 0) return 4;
    printf("NPROC=0 fork errno=%d\n", errno);
    puts("end");
    return 0;
}
