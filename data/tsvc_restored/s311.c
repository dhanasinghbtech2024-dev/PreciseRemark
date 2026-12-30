float s311(int LEN, float *a) {
    float sum = (float)0.;
    for (int i = 0; i < LEN; i++) {
        sum += a[i];
    }
    return sum;
}
