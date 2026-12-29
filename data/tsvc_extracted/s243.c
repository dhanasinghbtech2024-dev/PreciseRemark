void s243(int LEN, float *a, float *b, float *c, float *d, float *e) {
for (int i = 0; i < LEN-1; i++) {
            a[i] = b[i] + c[i  ] * d[i];
            b[i] = a[i] + d[i  ] * e[i];
            a[i] = b[i] + a[i+1] * d[i];
        }
}
