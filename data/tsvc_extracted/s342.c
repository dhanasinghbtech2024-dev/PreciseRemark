void s342(int LEN, float *a, float *b) {
int j = 0;
j = -1;
        for (int i = 0; i < LEN; i++) {
            if (a[i] > (float)0.) {
                j++;
                a[i] = b[j];
            }
        }
}
