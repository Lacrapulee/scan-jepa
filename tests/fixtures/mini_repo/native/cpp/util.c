#include <stdio.h>
#include "util.h"

/* static : visible seulement dans util.c */
static int helper(int x) {
    return x + 1;
}

int compute(int x) {
    return helper(x) * 2;
}
