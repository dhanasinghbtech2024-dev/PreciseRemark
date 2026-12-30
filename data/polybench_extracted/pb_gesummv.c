void pb_gesummv(int LEN, float *y, float *tmp, float *A, float *B, float *x) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    float alpha = 1.5f, beta = 1.2f;
    for (int i = 0; i < N; i++) {
        tmp[i] = 0.0f;
        y[i] = 0.0f;
        for (int j = 0; j < N; j++) {
            tmp[i] = A[i * N + j] * x[j] + tmp[i];
            y[i] = B[i * N + j] * x[j] + y[i];
        }
        y[i] = alpha * tmp[i] + beta * y[i];
    }
}
