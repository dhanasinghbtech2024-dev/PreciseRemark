float hv_weighted_sum(int LEN, float *a, float *w) {
    float s = 0.0f;
    for (int i = 0; i < LEN; i++) {
        if (w[i] > 0.0f) s += a[i] * w[i];
    }
    return s;
}
