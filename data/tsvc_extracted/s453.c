void s453(int LEN, float *a, float *b) {
float s;
s = 0.;
        for (int i = 0; i < LEN; i++) {
            s += (float)2.;
            a[i] = s * b[i];
        }
}
