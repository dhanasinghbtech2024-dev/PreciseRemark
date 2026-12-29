void s252(int LEN, float *a, float *b, float *c) {
float t, s;
t = (float) 0.;
        for (int i = 0; i < LEN; i++) {
            s = b[i] * c[i];
            a[i] = s + t;
            t = s;
        }
}
