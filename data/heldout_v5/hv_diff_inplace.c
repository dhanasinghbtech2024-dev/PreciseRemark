void hv_diff_inplace(int LEN, float *a, float *b, float *c) {
    for (int i = 0; i < LEN - 1; i++) {
        a[i] = b[i] - c[i];
        b[i] = a[i + 1] + c[i];
    }
}
