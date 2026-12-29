void s1279(int LEN, float *a, float *b, float *c, float *d, float *e) {
for (int i = 0; i < LEN; i++) {
            if (a[i] < (float)0.) {
                if (b[i] > a[i]) {
                    c[i] += d[i] * e[i];
                }
            }
        }
}
