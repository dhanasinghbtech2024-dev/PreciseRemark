void hv_sign_branch(int LEN, float *y, float *x, float *a, float *b) {
    for (int i = 0; i < LEN; i++) {
        if (x[i] > 0.0f) y[i] = a[i] * x[i];
        else y[i] = b[i] * x[i];
    }
}
