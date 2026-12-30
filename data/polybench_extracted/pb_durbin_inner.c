void pb_durbin_inner(int LEN, float *y, float *r, float *z) {
    y[0] = -r[0];
    float beta = 1.0f;
    float alpha = -r[0];
    for (int k = 1; k < LEN; k++) {
        beta = (1.0f - alpha * alpha) * beta;
        float sum = 0.0f;
        for (int i = 0; i < k; i++) {
            sum += r[k - i - 1] * y[i];
        }
        alpha = -(r[k] + sum) / (beta == 0.0f ? 1.0f : beta);
        for (int i = 0; i < k; i++) {
            z[i] = y[i] + alpha * y[k - i - 1];
        }
        for (int i = 0; i < k; i++) {
            y[i] = z[i];
        }
        y[k] = alpha;
    }
}
