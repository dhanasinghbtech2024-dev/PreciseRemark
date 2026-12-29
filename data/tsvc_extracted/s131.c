void s131(int LEN, float *a, float *b) {
int m  = 1;
for (int i = 0; i < LEN - 1; i++) {
            a[i] = a[i + m] + b[i];
        }
}
