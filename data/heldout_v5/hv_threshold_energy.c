void hv_threshold_energy(int LEN, float *e, float *s, float *r) {
    for (int i = 0; i < LEN; i++) {
        if (s[i] * s[i] > r[i]) e[i] += s[i] * s[i];
    }
}
