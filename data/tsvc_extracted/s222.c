void s222(int LEN, float *a, float *b, float *c, float *e) {
for (int i = 1; i < LEN; i++) {
            a[i] += b[i] * c[i];
            e[i] = e[i - 1] * e[i - 1];
            a[i] -= b[i] * c[i];
        }
}
