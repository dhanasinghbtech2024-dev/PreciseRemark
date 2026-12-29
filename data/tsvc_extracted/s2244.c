void s2244(int LEN, float *a, float *b, float *c, float *e) {
for (int i = 0; i < LEN-1; i++) {
            a[i+1] = b[i] + e[i];
            a[i] = b[i] + c[i];
        }
}
