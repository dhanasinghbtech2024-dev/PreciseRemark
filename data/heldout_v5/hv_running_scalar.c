void hv_running_scalar(int LEN, float *a, float *b, float *c) {
    float s = 0.0f;
    for (int i = 0; i < LEN; i++) {
        a[i] = b[i] + s;
        s = b[i] * c[i];
    }
}
