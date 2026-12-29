void s279(int LEN, float *a, float *b, float *c, float *d, float *e) {
for (int i = 0; i < LEN; i++) {
            if (a[i] > (float)0.) {
                goto L20;
            }
            b[i] = -b[i] + d[i] * d[i];
            if (b[i] <= a[i]) {
                goto L30;
            }
            c[i] += d[i] * e[i];
            goto L30;
L20:
            c[i] = -c[i] + e[i] * e[i];
L30:
            a[i] = b[i] + c[i] * d[i];
        }
}
