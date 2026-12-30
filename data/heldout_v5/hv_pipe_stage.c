void hv_pipe_stage(int LEN, float *x, float *y, float *z, float *k) {
    for (int i = 0; i < LEN - 1; i++) {
        x[i + 1] = y[i] + k[i];
        y[i] = k[i] * 0.5f;
        z[i] = x[i] * 3.0f;
    }
}
