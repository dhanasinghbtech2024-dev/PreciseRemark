void hv_cross_dep_step(int LEN, float *a, float *b, float *c) {
    for (int i = 1; i < LEN; i++) {
        a[i] = b[i - 1] + c[i];
        b[i] = a[i] * 0.5f + c[i];
    }
}
