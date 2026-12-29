void s2251(int LEN, float *a, float *b, float *c, float *d, float *e) {
float s = (float)0.0;
        for (int i = 0; i < LEN; i++) {
            a[i] = s*e[i];
            s = b[i]+c[i];
            b[i] = a[i]+d[i];
        }
}
