float s313(int LEN, float *a, float *b) {
    float dot = (float)0.;
    for (int i = 0; i < LEN; i++) {
        dot += a[i] * b[i];
    }
    return dot;
}
