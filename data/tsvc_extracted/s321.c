void s321(int LEN, float *a, float *b) {
for (int i = 1; i < LEN; i++) {
            a[i] += a[i-1] * b[i];
        }
}
