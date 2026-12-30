int hv_last_above(int LEN, float *a) {
    int j = -1;
    for (int i = 0; i < LEN; i++) {
        if (a[i] > 0.5f) j = i;
    }
    return j;
}
