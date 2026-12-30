void hv_compact_pos(int LEN, float *out, float *in) {
    int j = 0;
    for (int i = 0; i < LEN; i++) {
        if (in[i] > 0.0f) {
            out[j] = in[i];
            j++;
        }
    }
}
