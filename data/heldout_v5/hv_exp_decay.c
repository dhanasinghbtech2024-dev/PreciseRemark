#include <math.h>
void hv_exp_decay(int LEN, float *out, float *x, float *rate) {
    for (int i = 0; i < LEN; i++) {
        out[i] = x[i] * expf(-rate[i]);
    }
}
