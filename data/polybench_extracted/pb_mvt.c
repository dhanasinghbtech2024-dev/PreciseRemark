void pb_mvt(int LEN, float *x1, float *x2, float *A, float *y1, float *y2) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            x1[i] = x1[i] + A[i * N + j] * y1[j];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            x2[i] = x2[i] + A[j * N + i] * y2[j];
}
