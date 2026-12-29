void s1281(int LEN, float *a, float *b, float *c, float *d, float *e) {
float x;
for (int i = 0; i < LEN; i++) {
            x = b[i]*c[i] + a[i]*d[i] + e[i];
            a[i] = x-(float)1.0;
            b[i] = x;
        }
}
