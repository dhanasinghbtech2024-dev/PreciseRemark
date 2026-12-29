void s319(int LEN, float *a, float *b, float *c, float *d, float *e) {
float sum;
sum = 0.;
        for (int i = 0; i < LEN; i++) {
            a[i] = c[i] + d[i];
            sum += a[i];
            b[i] = c[i] + e[i];
            sum += b[i];
        }
}
