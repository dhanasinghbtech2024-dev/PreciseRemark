float hv_dot_unroll4(int LEN, float *a, float *b) {
    float s = 0.0f;
    for (int i = 0; i + 3 < LEN; i += 4) {
        s = s + a[i]*b[i] + a[i+1]*b[i+1] + a[i+2]*b[i+2] + a[i+3]*b[i+3];
    }
    return s;
}
