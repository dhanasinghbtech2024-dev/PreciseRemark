void pb_trisolv(int LEN, float *x, float *b, float *L) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++) {
        x[i] = b[i];
        for (int j = 0; j < i; j++) {
            x[i] -= L[i * N + j] * x[j];
        }
        float d = L[i * N + i];
        x[i] = x[i] / (d == 0.0f ? 1.0f : d);
    }
}
