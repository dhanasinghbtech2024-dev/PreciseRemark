void s1213(int LEN, float *a, float *b, float *c, float *d) {
for (int i = 1; i < LEN-1; i++) {
            a[i] = b[i-1]+c[i];
            b[i] = a[i+1]*d[i];
        }
}
