void s331(int LEN, float *a) {
int j;
float chksum;
j = -1;
        for (int i = 0; i < LEN; i++) {
            if (a[i] < (float)0.) {
                j = i;
            }
        }
        chksum = (float) j;
}
