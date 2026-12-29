void s4117(int LEN, float *a, float *b, float *c, float *d) {
for (int i = 0; i < LEN; i++) {
            a[i] = b[i] + c[i/2] * d[i];
        }
}
