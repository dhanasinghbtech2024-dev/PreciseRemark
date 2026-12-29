void s111(int LEN, float *a, float *b) {
for (int i = 1; i < LEN; i += 2) {
            a[i] = a[i - 1] + b[i];
        }
}
