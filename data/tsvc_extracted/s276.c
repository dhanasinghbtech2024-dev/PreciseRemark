void s276(int LEN, float *a, float *b, float *c, float *d) {
int mid = (LEN/2);
for (int i = 0; i < LEN; i++) {
            if (i+1 < mid) {
                a[i] += b[i] * c[i];
            } else {
                a[i] += b[i] * d[i];
            }
        }
}
