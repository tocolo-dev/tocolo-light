#include "lexcount.h"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    LexcountCounter *counter = NULL;
    char *result = lexcount_v2_open(argv[1], argv[2], 0, &counter);
    if (!result && counter) result = lexcount_v2_count(counter, argv[3]);
    if (!result) return 3;
    puts(result);
    lexcount_v2_free(result);
    if (counter) lexcount_v2_close(counter);
    return 0;
}
