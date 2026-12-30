void hv_wrap_two_prev(int LEN, float *out, float *x) {
    float p1 = x[LEN - 1];
    float p2 = x[LEN - 2];
    for (int i = 0; i < LEN; i++) {
        out[i] = (x[i] + p1 + p2) * 0.333f;
        p2 = p1;
        p1 = x[i];
    }
}
