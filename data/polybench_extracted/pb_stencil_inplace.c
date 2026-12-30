void pb_stencil_inplace(int LEN, float *a, float *b) {
    for (int i = 1; i < LEN - 1; i++) {
        a[i] = 0.5f * (a[i + 1] + b[i]);
        b[i] = b[i] + a[i - 1] * 0.25f;
    }
}
