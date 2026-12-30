float hv_max_abs(int LEN, float *a) {
    float m = 0.0f;
    for (int i = 0; i < LEN; i++) {
        float v = a[i] >= 0.0f ? a[i] : -a[i];
        if (v > m) m = v;
    }
    return m;
}
