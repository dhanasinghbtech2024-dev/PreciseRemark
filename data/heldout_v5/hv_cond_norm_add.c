void hv_cond_norm_add(int LEN, float *dst, float *src, float *den) {
    for (int i = 0; i < LEN; i++) {
        if (den[i] > 1e-3f) dst[i] += src[i] / den[i];
    }
}
