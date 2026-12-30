void hv_iir1_with_indep(int LEN, float *y, float *x, float *z, float *c) {
    for (int i = 1; i < LEN; i++) {
        z[i] = x[i] * c[i];
        y[i] = 0.8f * y[i - 1] + 0.2f * x[i];
    }
}
