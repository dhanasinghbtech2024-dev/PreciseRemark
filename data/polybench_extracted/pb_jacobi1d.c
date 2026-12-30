void pb_jacobi1d(int LEN, float *A, float *B) {
    for (int t = 0; t < 4; t++) {
        for (int i = 1; i < LEN - 1; i++)
            B[i] = 0.33333f * (A[i - 1] + A[i] + A[i + 1]);
        for (int i = 1; i < LEN - 1; i++)
            A[i] = 0.33333f * (B[i - 1] + B[i] + B[i + 1]);
    }
}
