void pb_gemver(int LEN, float *A, float *x, float *w,
               float *u1, float *v1, float *u2, float *v2, float *y, float *z) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    float alpha = 1.5f, beta = 1.2f;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            A[i * N + j] = A[i * N + j] + u1[i] * v1[j] + u2[i] * v2[j];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            x[i] = x[i] + beta * A[j * N + i] * y[j];
    for (int i = 0; i < N; i++)
        x[i] = x[i] + z[i];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            w[i] = w[i] + alpha * A[i * N + j] * x[j];
}
