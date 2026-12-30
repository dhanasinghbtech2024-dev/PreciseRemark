void hv_switch_scale(int LEN, float *a, float *b, float *c, int *mode) {
    for (int i = 0; i < LEN; i++) {
        switch (mode[i] & 3) {
            case 0: a[i] += b[i]; break;
            case 1: a[i] += c[i]; break;
            case 2: a[i] += b[i] * c[i]; break;
            default: a[i] += b[i] - c[i]; break;
        }
    }
}
