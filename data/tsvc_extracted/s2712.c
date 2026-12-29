void s2712(int LEN, float *a, float *b, float *c) {
for (int i = 0; i < LEN; i++) {
            if (a[i] > b[i]) {
                a[i] += b[i] * c[i];
            }
        }
}
