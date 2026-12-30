void hv_abs_blend_add(int LEN, float *out, float *x, float *gain) {
    for (int i = 0; i < LEN; i++) {
        if (gain[i] > 0.5f) out[i] += (x[i] >= 0.0f ? x[i] : -x[i]) * gain[i];
    }
}
