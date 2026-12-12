#include "tocolo.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    TocoloCounter *counter = NULL;
    char *result = tocolo_v2_open(argv[1], argv[2], 0, &counter);
    if (!result && counter) result = tocolo_v2_count(counter, argv[3]);
    if (!result) return 3;
    int failed = strncmp(result, "{\"error\":", 9) == 0;
    fprintf(failed ? stderr : stdout, "%s\n", result);
    tocolo_v2_free(result);
    if (counter) tocolo_v2_close(counter);
    return failed ? 42 : 0;
}
