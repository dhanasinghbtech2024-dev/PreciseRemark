void pb_jacobi2d(int LEN, float *A, float *B) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int t = 0; t < 4; t++) {
        for (int i = 1; i < N - 1; i++)
            for (int j = 1; j < N - 1; j++)
                B[i * N + j] = 0.2f * (A[i * N + j] + A[i * N + j - 1] + A[i * N + j + 1]
                                       + A[(i + 1) * N + j] + A[(i - 1) * N + j]);
        for (int i = 1; i < N - 1; i++)
            for (int j = 1; j < N - 1; j++)
                A[i * N + j] = 0.2f * (B[i * N + j] + B[i * N + j - 1] + B[i * N + j + 1]
                                       + B[(i + 1) * N + j] + B[(i - 1) * N + j]);
    }
}
