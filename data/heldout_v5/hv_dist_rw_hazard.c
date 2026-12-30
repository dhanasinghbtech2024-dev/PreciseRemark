void hv_dist_rw_hazard(int LEN, float *a, float *b, float *c, float *d) {
    for (int i = 0; i < LEN - 1; i++) {
        a[i + 1] = b[i] * 2.0f + c[i];
        b[i] = c[i] - d[i];
        d[i] = a[i] + b[i];
    }
}
