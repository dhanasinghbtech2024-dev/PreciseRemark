void hv_payoff_accum(int LEN, float *p, float *s, float *k, float *w) {
    for (int i = 0; i < LEN; i++) {
        if (s[i] > k[i]) p[i] += w[i] * (s[i] - k[i]);
    }
}
