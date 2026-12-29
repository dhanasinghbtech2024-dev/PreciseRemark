void s123(int LEN, float *a, float *b, float *c, float *d, float *e) {
int j;
j = -1;
        for (int i = 0; i < (LEN/2); i++) {
            j++;
            a[j] = b[i] + d[i] * e[i];
            if (c[i] > (float)0.) {
                j++;
                a[j] = c[i] + d[i] * e[i];
            }
        }
}
