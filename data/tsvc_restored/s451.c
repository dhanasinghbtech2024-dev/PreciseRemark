#include <math.h>
void s451(int LEN, float *a, float *b, float *c) {
    for (int i = 0; i < LEN; i++) {
        a[i] = sinf(b[i]) + cosf(c[i]);
    }
}
