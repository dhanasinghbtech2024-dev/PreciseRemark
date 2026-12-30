void hv_split_half_bias(int LEN, float *a, float *b, float *c) {
    int mid = LEN / 2;
    for (int i = 0; i < LEN; i++) {
        if (i < mid) a[i] += b[i] * 2.0f;
        else a[i] += c[i] * 0.5f;
    }
}
