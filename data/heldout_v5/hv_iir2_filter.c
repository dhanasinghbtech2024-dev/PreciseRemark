void hv_iir2_filter(int LEN, float *y, float *x) {
    for (int i = 2; i < LEN; i++) {
        y[i] = x[i] + 0.5f * y[i - 1] - 0.25f * y[i - 2];
    }
}
