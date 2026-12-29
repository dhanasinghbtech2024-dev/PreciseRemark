void s221(int LEN, float *a, float *b, float *c, float *d) {
for (int i = 1; i < LEN; i++) {
            a[i] += c[i] * d[i];
            b[i] = b[i - 1] + a[i] + d[i];
        }
}
