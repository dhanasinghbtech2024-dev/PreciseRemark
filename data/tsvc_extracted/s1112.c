void s1112(int LEN, float *a, float *b) {
for (int i = LEN - 1; i >= 0; i--) {
            a[i] = b[i] + (float) 1.;
        }
}
