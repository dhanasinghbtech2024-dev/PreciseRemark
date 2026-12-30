void pb_bicg(int LEN, float *s, float *q, float *r, float *A, float *p) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++) s[i] = 0.0f;
    for (int i = 0; i < N; i++) {
        q[i] = 0.0f;
        for (int j = 0; j < N; j++) {
            s[j] = s[j] + r[i] * A[i * N + j];
            q[i] = q[i] + A[i * N + j] * p[j];
        }
    }
}
