void hv_deadzone_update(int LEN, float *a, float *b, float *c, float *d) {
    for (int i = 0; i < LEN; i++) {
        if (b[i] > d[i] || b[i] < -d[i]) a[i] += b[i] * c[i];
    }
}
