void pb_gemm(int LEN, float *C, float *A, float *B) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    float alpha = 1.5f, beta = 1.2f;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++)
            C[i * N + j] *= beta;
        for (int k = 0; k < N; k++) {
            for (int j = 0; j < N; j++)
                C[i * N + j] += alpha * A[i * N + k] * B[k * N + j];
        }
    }
}
