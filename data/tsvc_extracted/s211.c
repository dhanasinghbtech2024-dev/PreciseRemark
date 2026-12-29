void s211(int LEN, float *a, float *b, float *c, float *d, float *e) {
for (int i = 1; i < LEN-1; i++) {
            a[i] = b[i - 1] + c[i] * d[i];
            b[i] = b[i + 1] - e[i] * d[i];
        }
}
