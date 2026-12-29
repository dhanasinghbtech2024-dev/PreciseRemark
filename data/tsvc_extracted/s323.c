void s323(int LEN, float *a, float *b, float *c, float *d, float *e) {
for (int i = 1; i < LEN; i++) {
            a[i] = b[i-1] + c[i] * d[i];
            b[i] = a[i] + c[i] * e[i];
        }
}
