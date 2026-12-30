float hv_argmin_val(int LEN, float *a) {
    float m = a[0];
    int idx = 0;
    for (int i = 1; i < LEN; i++) {
        if (a[i] < m) {
            m = a[i];
            idx = i;
        }
    }
    return m + (float)idx;
}
