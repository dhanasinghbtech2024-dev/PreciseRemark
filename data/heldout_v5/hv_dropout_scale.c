void hv_dropout_scale(int LEN, float *y, float *x, float *mask, float *scale) {
    for (int i = 0; i < LEN; i++) {
        if (mask[i] > 0.0f) y[i] = x[i] * scale[i];
        else y[i] = 0.0f;
    }
}
