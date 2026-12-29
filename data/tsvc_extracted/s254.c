void s254(int LEN, float *a, float *b) {
float x;
x = b[LEN-1];
        for (int i = 0; i < LEN; i++) {
            a[i] = (b[i] + x) * (float).5;
            x = b[i];
        }
}
