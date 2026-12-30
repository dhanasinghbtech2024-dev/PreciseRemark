void hv_leaky_relu_acc(int LEN, float *y, float *w, float *x) {
    for (int i = 0; i < LEN; i++) {
        if (x[i] > 0.0f) y[i] += w[i] * x[i];
    }
}
