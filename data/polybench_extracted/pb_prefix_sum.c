void pb_prefix_sum(int LEN, float *out, float *in) {
    if (LEN <= 0) return;
    out[0] = in[0];
    for (int i = 1; i < LEN; i++) {
        out[i] = out[i - 1] + in[i];
    }
}
