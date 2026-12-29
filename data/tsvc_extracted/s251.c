void s251(int LEN, float *a, float *b, float *c, float *d) {
float s;
for (int i = 0; i < LEN; i++) {
            s = b[i] + c[i] * d[i];
            a[i] = s * s;
        }
}
