void s121(int LEN, float *a, float *b) {
int j;
for (int i = 0; i < LEN-1; i++) {
            j = i + 1;
            a[i] = a[j] + b[i];
        }
}
