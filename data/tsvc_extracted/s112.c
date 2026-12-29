void s112(int LEN, float *a, float *b) {
for (int i = LEN - 2; i >= 0; i--) {
            a[i+1] = a[i] + b[i];
        }
}
