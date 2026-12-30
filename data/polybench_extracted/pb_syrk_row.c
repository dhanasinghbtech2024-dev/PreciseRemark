void pb_syrk_row(int LEN, float *C, float *A) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    float alpha = 1.5f, beta = 1.2f;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j <= i; j++)
            C[i * N + j] *= beta;
        for (int k = 0; k < N; k++)
            for (int j = 0; j <= i; j++)
                C[i * N + j] += alpha * A[i * N + k] * A[j * N + k];
    }
}
