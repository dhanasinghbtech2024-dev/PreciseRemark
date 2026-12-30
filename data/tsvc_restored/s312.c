float s312(int LEN, float *a) {
    float prod = (float)1.;
    for (int i = 0; i < LEN; i++) {
        prod *= a[i];
    }
    return prod;
}
