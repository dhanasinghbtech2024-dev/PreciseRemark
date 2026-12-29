void s281(int LEN, float *a, float *b, float *c) {
float x;
for (int i = 0; i < LEN; i++) {
            x = a[LEN-i-1] + b[i] * c[i];
            a[i] = x-(float)1.0;
            b[i] = x;
        }
}
