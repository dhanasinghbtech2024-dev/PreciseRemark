void s253(int LEN, float *a, float *b, float *c, float *d) {
float s;
for (int i = 0; i < LEN; i++) {
            if (a[i] > b[i]) {
                s = a[i] - b[i] * d[i];
                c[i] += s;
                a[i] = s;
            }
        }
}
