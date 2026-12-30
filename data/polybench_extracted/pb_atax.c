void pb_atax(int LEN, float *y, float *tmp, float *A, float *x) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++) y[i] = 0.0f;
    for (int i = 0; i < N; i++) {
        tmp[i] = 0.0f;
        for (int j = 0; j < N; j++)
            tmp[i] = tmp[i] + A[i * N + j] * x[j];
        for (int j = 0; j < N; j++)
            y[j] = y[j] + A[i * N + j] * tmp[i];
    }
}
