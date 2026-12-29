void s173(int LEN, float *a, float *b) {
int k = LEN/2;
for (int i = 0; i < LEN/2; i++) {
            a[i+k] = a[i] + b[i];
        }
}
