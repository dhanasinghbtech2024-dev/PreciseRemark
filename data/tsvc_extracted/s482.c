void s482(int LEN, float *a, float *b, float *c) {
for (int i = 0; i < LEN; i++) {
            a[i] += b[i] * c[i];
            if (c[i] > b[i]) break;
        }
}
