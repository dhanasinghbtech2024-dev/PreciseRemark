void s1221(int LEN, float *a, float *b) {
for (int i = 4; i < LEN; i++) {
            b[i] = b[i - 4] + a[i];
        }
}
