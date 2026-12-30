#include <math.h>
void pb_cholesky_row(int LEN, float *A) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < i; j++) {
            for (int k = 0; k < j; k++)
                A[i * N + j] -= A[i * N + k] * A[j * N + k];
            float d = A[j * N + j];
            A[i * N + j] /= (d == 0.0f ? 1.0f : d);
        }
        for (int k = 0; k < i; k++)
            A[i * N + i] -= A[i * N + k] * A[i * N + k];
        float v = A[i * N + i];
        A[i * N + i] = sqrtf(v > 0.0f ? v : 1.0f);
    }
}
