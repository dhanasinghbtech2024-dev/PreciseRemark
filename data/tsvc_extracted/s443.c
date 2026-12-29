void s443(int LEN, float *a, float *b, float *c, float *d) {
for (int i = 0; i < LEN; i++) {
            if (d[i] <= (float)0.) {
                goto L20;
            } else {
                goto L30;
            }
L20:
            a[i] += b[i] * c[i];
            goto L50;
L30:
            a[i] += b[i] * b[i];
L50:
            ;
        }
}
