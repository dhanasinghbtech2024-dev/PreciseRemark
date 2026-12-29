void s244(int LEN, float *a, float *b, float *c, float *d) {
for (int i = 0; i < LEN-1; ++i) {
            a[i] = b[i] + c[i] * d[i];
            b[i] = c[i] + b[i];
            a[i+1] = b[i] + a[i+1] * d[i];
        }
}
