void s431(int LEN, float *a, float *b) {
int k1=1;
int k2=2;
int k=2*k1-k2;
for (int i = 0; i < LEN; i++) {
            a[i] = a[i+k] + b[i];
        }
}
