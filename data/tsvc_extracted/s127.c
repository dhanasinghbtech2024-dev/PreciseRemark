void s127(int LEN, float *a, float *b, float *c, float *d, float *e) {
int j;
j = -1;
        for (int i = 0; i < LEN/2; i++) {
            j++;
            a[j] = b[i] + c[i] * d[i];
            j++;
            a[j] = b[i] + d[i] * e[i];
        }
}
