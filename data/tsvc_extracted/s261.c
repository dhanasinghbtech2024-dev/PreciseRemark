void s261(int LEN, float *a, float *b, float *c, float *d) {
float t;
for (int i = 1; i < LEN; ++i) {
            t = a[i] + b[i];
            a[i] = t + c[i-1];
            t = c[i] * d[i];
            c[i] = t;
        }
}
