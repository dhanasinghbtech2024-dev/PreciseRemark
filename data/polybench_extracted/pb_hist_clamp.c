void pb_hist_clamp(int LEN, float *a, float *b, float *c) {
    for (int i = 0; i < LEN; i++) {
        if (b[i] > 1.0f)
            a[i] = a[i] + b[i] * c[i];
        else if (b[i] < -1.0f)
            a[i] = a[i] - b[i] * c[i];
    }
}
