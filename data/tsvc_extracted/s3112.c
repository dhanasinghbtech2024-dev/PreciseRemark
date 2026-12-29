void s3112(int LEN, float *a, float *b) {
float sum;
sum = (float)0.0;
        for (int i = 0; i < LEN; i++) {
            sum += a[i];
            b[i] = sum;
        }
}
