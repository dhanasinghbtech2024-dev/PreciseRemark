void s452(int LEN, float *a, float *b, float *c) {
for (int i = 0; i < LEN; i++) {
            a[i] = b[i] + c[i] * (float) (i+1);
        }
}
