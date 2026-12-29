void s255(int LEN, float *a, float *b) {
float x, y;
x = b[LEN-1];
        y = b[LEN-2];
        for (int i = 0; i < LEN; i++) {
            a[i] = (b[i] + x + y) * (float).333;
            y = x;
            x = b[i];
        }
}
