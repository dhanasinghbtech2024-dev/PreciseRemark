void hv_dual_cond_store(int LEN, float *a, float *b, float *c, float *d) {
    for (int i = 0; i < LEN; i++) {
        float t = c[i] * d[i];
        if (b[i] > 0.0f) a[i] += t;
        if (b[i] < 0.0f) d[i] += t;
    }
}
