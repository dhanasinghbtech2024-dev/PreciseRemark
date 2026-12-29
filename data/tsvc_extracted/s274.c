void s274(int LEN, float *a, float *b, float *c, float *d, float *e) {
for (int i = 0; i < LEN; i++) {
            a[i] = c[i] + e[i] * d[i];
            if (a[i] > (float)0.) {
                b[i] = a[i] + b[i];
            } else {
                a[i] = d[i] * e[i];
            }
        }
}
