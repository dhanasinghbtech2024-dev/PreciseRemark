void hv_ema_dual(int LEN, float *e, float *s, float *out) {
    for (int i = 1; i < LEN; i++) {
        out[i] = s[i] * s[i];
        e[i] = 0.9f * e[i - 1] + 0.1f * s[i];
    }
}
