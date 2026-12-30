void hv_const_step_Ramp(int LEN, float *a, float *b) {
    float s = 0.0f;
    for (int i = 0; i < LEN; i++) {
        s += 0.25f;
        a[i] = b[i] + s;
    }
}
