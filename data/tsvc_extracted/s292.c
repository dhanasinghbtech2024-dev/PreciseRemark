void s292(int LEN, float *a, float *b) {
int im1, im2;
im1 = LEN-1;
        im2 = LEN-2;
        for (int i = 0; i < LEN; i++) {
            a[i] = (b[i] + b[im1] + b[im2]) * (float).333;
            im2 = im1;
            im1 = i;
        }
}
