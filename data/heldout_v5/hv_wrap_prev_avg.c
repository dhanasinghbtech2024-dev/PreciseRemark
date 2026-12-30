void hv_wrap_prev_avg(int LEN, float *out, float *x, float *w) {
    float prev = x[LEN - 1];
    for (int i = 0; i < LEN; i++) {
        out[i] = 0.5f * (x[i] + prev) * w[i];
        prev = x[i];
    }
}
