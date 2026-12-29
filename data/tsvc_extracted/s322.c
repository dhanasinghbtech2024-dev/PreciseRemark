void s322(int LEN, float *a, float *b, float *c) {
for (int i = 2; i < LEN; i++) {
            a[i] = a[i] + a[i - 1] * b[i] + a[i - 2] * c[i];
        }
}
