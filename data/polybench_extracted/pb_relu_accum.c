void pb_relu_accum(int LEN, float *y, float *x, float *w) {
    for (int i = 0; i < LEN; i++) {
        if (x[i] > 0.0f) {
            y[i] += x[i] * w[i];
        }
    }
}
