void s1244(int LEN, float *a, float *b, float *c, float *d) {
for (int i = 0; i < LEN-1; i++) {
            a[i] = b[i] + c[i] * c[i] + b[i]*b[i] + c[i];
            d[i] = a[i] + a[i+1];
        }
}
