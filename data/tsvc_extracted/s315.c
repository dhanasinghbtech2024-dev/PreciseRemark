void s315(int LEN, float *a) {
float x, chksum;
int index;
x = a[0];
        index = 0;
        for (int i = 0; i < LEN; ++i) {
            if (a[i] > x) {
                x = a[i];
                index = i;
            }
        }
        chksum = x + (float) index;
}
