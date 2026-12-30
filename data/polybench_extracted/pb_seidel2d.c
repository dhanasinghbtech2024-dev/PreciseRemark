void pb_seidel2d(int LEN, float *A) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int t = 0; t < 4; t++) {
        for (int i = 1; i <= N - 2; i++)
            for (int j = 1; j <= N - 2; j++)
                A[i * N + j] = (A[(i - 1) * N + j - 1] + A[(i - 1) * N + j] + A[(i - 1) * N + j + 1]
                                + A[i * N + j - 1] + A[i * N + j] + A[i * N + j + 1]
                                + A[(i + 1) * N + j - 1] + A[(i + 1) * N + j] + A[(i + 1) * N + j + 1]) / 9.0f;
    }
}
