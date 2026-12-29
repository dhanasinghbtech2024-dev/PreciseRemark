void s1251(int LEN, float *a, float *b, float *c, float *d, float *e) {
float s;
for (int i = 0; i < LEN; i++) {
            s = b[i]+c[i];
            b[i] = a[i]+d[i];
            a[i] = s*e[i];
        }
}
