void s2711(int LEN, float *a, float *b, float *c) {
for (int i = 0; i < LEN; i++) {
            if (b[i] != (float)0.0) {
                a[i] += b[i] * c[i];
            }
        }
}
