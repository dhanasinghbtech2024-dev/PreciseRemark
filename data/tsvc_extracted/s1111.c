void s1111(int LEN, float *a, float *b, float *c, float *d) {
for (int i = 0; i < LEN/2; i++) {
            a[2*i] = c[i] * b[i] + d[i] * b[i] + c[i] * c[i] + d[i] * b[i] + d[i] * c[i];
        }
}
