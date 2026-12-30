float s3111(int LEN, float *a) {
    float sum = (float)0.;
    for (int i = 0; i < LEN; i++) {
        if (a[i] > (float)0.) {
            sum += a[i];
        }
    }
    return sum;
}
