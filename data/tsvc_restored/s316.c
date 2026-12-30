float s316(int LEN, float *a) {
    float x = a[0];
    for (int i = 1; i < LEN; ++i) {
        if (a[i] < x) {
            x = a[i];
        }
    }
    return x;
}
