void hv_hinge_grad(int LEN, float *g, float *m, float *x) {
    for (int i = 0; i < LEN; i++) {
        if (m[i] < 1.0f) g[i] += m[i] * x[i];
    }
}
