void s341(int LEN, float *a, float *b) {
int j;
j = -1;
        for (int i = 0; i < LEN; i++) {
            if (b[i] > (float)0.) {
                j++;
                a[j] = b[i];
            }
        }
}
