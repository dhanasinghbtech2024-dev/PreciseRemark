void s291(int LEN, float *a, float *b) {
int im1;
im1 = LEN-1;
        for (int i = 0; i < LEN; i++) {
            a[i] = (b[i] + b[im1]) * (float).5;
            im1 = i;
        }
}
