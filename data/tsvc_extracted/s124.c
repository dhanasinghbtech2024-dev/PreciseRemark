void s124(int LEN, float *a, float *b, float *c, float *d, float *e) {
int j;
j = -1;
        for (int i = 0; i < LEN; i++) {
            if (b[i] > (float)0.) {
                j++;
                a[j] = b[i] + d[i] * e[i];
            } else {
                j++;
                a[j] = c[i] + d[i] * e[i];
            }
        }
}
