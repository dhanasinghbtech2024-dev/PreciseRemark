void s441(int LEN, float *a, float *b, float *c, float *d) {
for (int i = 0; i < LEN; i++) {
            if (d[i] < (float)0.) {
                a[i] += b[i] * c[i];
            } else if (d[i] == (float)0.) {
                a[i] += b[i] * b[i];
            } else {
                a[i] += c[i] * c[i];
            }
        }
}
