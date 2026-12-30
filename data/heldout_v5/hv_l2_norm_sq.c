float hv_l2_norm_sq(int LEN, float *a, float *b) {
    float s = 0.0f;
    for (int i = 0; i < LEN; i++) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}
