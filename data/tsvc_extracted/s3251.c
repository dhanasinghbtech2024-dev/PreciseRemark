void s3251(int LEN, float *a, float *b, float *c, float *d, float *e) {
for (int i = 0; i < LEN-1; i++){
            a[i+1] = b[i]+c[i];
            b[i]   = c[i]*e[i];
            d[i]   = a[i]*e[i];
        }
}
