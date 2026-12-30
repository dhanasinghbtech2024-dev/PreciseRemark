void pb_fdtd2d(int LEN, float *ey, float *ex, float *hz, float *fict) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int t = 0; t < 4; t++) {
        for (int j = 0; j < N; j++)
            ey[j] = fict[t];
        for (int i = 1; i < N; i++)
            for (int j = 0; j < N; j++)
                ey[i * N + j] = ey[i * N + j] - 0.5f * (hz[i * N + j] - hz[(i - 1) * N + j]);
        for (int i = 0; i < N; i++)
            for (int j = 1; j < N; j++)
                ex[i * N + j] = ex[i * N + j] - 0.5f * (hz[i * N + j] - hz[i * N + j - 1]);
        for (int i = 0; i < N - 1; i++)
            for (int j = 0; j < N - 1; j++)
                hz[i * N + j] = hz[i * N + j] - 0.7f * (ex[i * N + j + 1] - ex[i * N + j]
                                                        + ey[(i + 1) * N + j] - ey[i * N + j]);
    }
}
