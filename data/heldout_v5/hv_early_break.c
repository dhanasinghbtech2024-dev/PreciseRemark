void hv_early_break(int LEN, float *a, float *b, float *c) {
    for (int i = 0; i < LEN; i++) {
        if (a[i] < -1e3f) break;
        a[i] += b[i] * c[i];
    }
}
