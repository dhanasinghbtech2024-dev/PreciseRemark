void s277(int LEN, float *a, float *b, float *c, float *d, float *e) {
for (int i = 0; i < LEN-1; i++) {
                if (a[i] >= (float)0.) {
                    goto L20;
                }
                if (b[i] >= (float)0.) {
                    goto L30;
                }
                a[i] += c[i] * d[i];
L30:
                b[i+1] = c[i] + d[i] * e[i];
L20:
;
        }
}
