void hv_jacobi_inplace(int LEN, float *u, float *rhs) {
    for (int i = 1; i < LEN - 1; i++) {
        u[i] = 0.5f * (u[i - 1] + u[i + 1] - rhs[i]);
    }
}
