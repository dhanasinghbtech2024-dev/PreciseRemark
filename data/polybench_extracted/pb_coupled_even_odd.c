void pb_coupled_even_odd(int LEN, float *a, float *b, float *c) {
    int j = 0;
    for (int i = 0; i < LEN / 2; i++) {
        a[i] = b[j] + c[i];
        b[j] = a[i] * 2.0f;
        j += 2;
    }
}
