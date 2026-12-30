void pb_stream_filter(int LEN, float *out, float *in) {
    int k = 0;
    for (int i = 0; i < LEN; i++) {
        if (in[i] > 0.0f) {
            out[k++] = in[i] * in[i];
        }
    }
}
