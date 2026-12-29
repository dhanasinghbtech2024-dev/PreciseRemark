void s273(int LEN, float *a, float *b, float *c, float *d, float *e) {
for (int i = 0; i < LEN; i++) {
            a[i] += d[i] * e[i];
            if (a[i] < (float)0.)
                b[i] += d[i] * e[i];
            c[i] += a[i] * d[i];
        }
}
