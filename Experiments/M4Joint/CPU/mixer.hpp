// The four hyper-connection streams ultimately contribute to the same
// channel. Produce those four partial results in one work unit and do
// the same ordered reduction before moving to the next channels.

static void mergeUp(int batch, const Matrix &m, const float *input, float *output, const float *normed) {
    assert(m.group == 64 && m.width == 8 && m.cols == 256 && m.rows == 8192);

    alignas(128) Pack x[T];
    const Pack *p[T];
    for (int i = 0; i < batch; ++i) {
        x[i].init(input + 256 * i, 256, 64, 8);
        p[i] = x + i;
    }
    LanePanel panels[2];
    bool lanes = (batch == 3 || batch == 4 || batch >= 6);
    if (lanes) {
        panels[0].pack(x, min(4, batch), 256);
        if (batch > 4)
            panels[1].pack(x + 4, batch - 4, 256);
    }
    auto produce = [&](int k, float *v) {
        if (lanes) {
            if (batch > 4)
                byPosition<8, 2>(m, k, panels, v);
            else
                byPosition<8, 1>(m, k, panels, v);
        } else if (batch == 1)
            v[0] = row<8, 64>(m, k, x[0]);
        else if (batch == 2)
            multiRow<8, 64, 2>(m, k, p, v);
        else {
            assert(batch == 5);
            multiRow<8, 64, 4>(m, k, p, v);
            v[4] = row<8, 64>(m, k, x[4]);
        }
    };
    constexpr int tile = 32;
    parallel(
        2048,
        [&](int lo, int hi) {
            assert(hi - lo <= 32);
            float up[4][32][T];
            for (int g = 0; g < 4; ++g)
                for (int i = lo; i < hi; ++i)
                    produce(g * 2048 + i, up[g][i - lo]);
            for (int t = 0; t < batch; ++t)
                for (int i = lo; i < hi; ++i) {
                    // The original release worker multiplies the odd streams
                    // and incorporates the even streams with FMLA. Make this
                    // explicit across optimization and instrumentation levels.
                    auto pair = [&](int g) {
                        const float *f = normed + t * 8192 + g * 2048 + i;
                        const float odd = f[2048] * sig(up[g + 1][i - lo][t]);
                        return fmaf(f[0], sig(up[g][i - lo][t]), odd);
                    };
                    output[t * 2048 + i] = r(0.25f * (pair(0) + pair(2)));
                }
        },
        tile);
}
