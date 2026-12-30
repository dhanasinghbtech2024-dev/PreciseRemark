void hv_wave_carry(int LEN, float *a, float *b, float *c, float *d) {
    for (int i = 1; i < LEN; i++) {
        d[i] = b[i] * c[i];
        a[i] = c[i - 1] + b[i];
        c[i] = a[i] - d[i];
    }
}
