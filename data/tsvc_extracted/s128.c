void s128(int LEN, float *a, float *b, float *c, float *d) {
int j, k;
j = -1;
        for (int i = 0; i < LEN/2; i++) {
            k = j + 1;
            a[i] = b[k] - d[i];
            j = k + 1;
            b[k] = a[i] + c[k];
        }
}
