void hv_band_clamp(int LEN, float *out, float *in, float *lo, float *hi) {
    for (int i = 0; i < LEN; i++) {
        if (in[i] < lo[i]) out[i] = lo[i];
        else if (in[i] > hi[i]) out[i] = hi[i];
        else out[i] = in[i];
    }
}
