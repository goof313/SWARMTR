// The Matter nano trainer, as GPU code.
//
// This must reproduce crates/matter-train in goof313/matter-network bit for bit:
// same weights, same hash, from the same spec and data. Proof of Training
// depends on it. Every sum below runs in the same fixed index order as the
// reference, and nothing here is floating point.
//
// Layout: one block of SW_HIDDEN threads trains one nano. Thread j owns hidden
// unit j, which makes the whole backward pass per-thread independent. The only
// serial step is the output sum, which thread 0 does in the reference's order —
// a warp reduction would be faster and would give a different answer.

#define SW_ONE 65536
#define SW_SHIFT 16
#define SW_MAX_ERR (4 * (long long)SW_ONE)
#define SW_HIDDEN 16
#define SW_N_IN 1024
// Input-to-hidden weights are int16, so the layer is 32 KB and lives in shared
// memory. That is the whole reason for this shape: with the weights resident in
// shared memory the training loop never touches global memory, and cards with
// weak random global access — mining cards especially — stop being crippled.
// Measured: in global memory, a CMP 30HX ran 7.5x slower than an RTX A400
// despite having 3.7x the cores.
typedef short sw_w1;
#define SW_W1_BYTES ((u64)SW_N_IN * SW_HIDDEN * sizeof(sw_w1))

// Arithmetic right shift, spelled out: C++17 leaves the sign behaviour of >> on
// negative values implementation-defined, and consensus cannot rest on that.
SW_DEVICE long long sw_asr(long long v, u32 n) {
    return v < 0 ? ~((~v) >> n) : (v >> n);
}

SW_DEVICE int sw_sub_shift(int v, long long g, u32 shift) {
    long long r = (long long)v - sw_asr(g, shift);
    if (r > 2147483647LL) r = 2147483647LL;
    if (r < -2147483648LL) r = -2147483648LL;
    return (int)r;
}

// The same, clamped to int16. Trained weights sit far inside this range, so the
// clamp is a guard, but it must saturate identically everywhere rather than wrap.
SW_DEVICE sw_w1 sw_sub_shift_w1(sw_w1 v, long long g, u32 shift) {
    long long r = (long long)v - sw_asr(g, shift);
    if (r > 32767LL) r = 32767LL;
    if (r < -32768LL) r = -32768LL;
    return (sw_w1)r;
}

// ---------------------------------------------------------------- tagged hash

// SHAKE256(tag ‖ 0x00 ‖ parts…)[32] — the reference's domain separation.
struct sw_tag_ctx {
    sh_shake s;
};

SW_DEVICE void sw_tag_begin(sw_tag_ctx* c, const char* tag) {
    sh_shake_init(&c->s);
    while (*tag) sh_shake_byte(&c->s, (u8)*tag++);
    sh_shake_byte(&c->s, 0u);
}

SW_DEVICE void sw_tag_end(sw_tag_ctx* c, u8 out[32]) {
    sh_shake_finish(&c->s);
    sh_squeeze_bytes(&c->s, out, 32);
}

SW_DEVICE void sw_put_u64_be(sh_shake* s, u64 v) {
    SW_UNROLL
    for (int i = 7; i >= 0; i--) sh_shake_byte(s, (u8)(v >> (8 * i)));
}

// ---------------------------------------------------------------- seeded stream

struct sw_stream {
    u8 block[32];
    u64 counter;
    u32 pos;
    const char* tag;
    const u8* seed;
};

SW_DEVICE void sw_stream_refill(sw_stream* st) {
    sw_tag_ctx c;
    sw_tag_begin(&c, st->tag);
    for (int i = 0; i < 32; i++) sh_shake_byte(&c.s, st->seed[i]);
    sw_put_u64_be(&c.s, st->counter);
    sw_tag_end(&c, st->block);
    st->counter++;
    st->pos = 0;
}

SW_DEVICE void sw_stream_init(sw_stream* st, const char* tag, const u8* seed) {
    st->counter = 0;
    st->pos = 32;
    st->tag = tag;
    st->seed = seed;
    sw_stream_refill(st);
}

SW_DEVICE u32 sw_next_u32(sw_stream* st) {
    if (st->pos + 4 > 32) sw_stream_refill(st);
    u32 v = ((u32)st->block[st->pos] << 24) | ((u32)st->block[st->pos + 1] << 16) | ((u32)st->block[st->pos + 2] << 8) |
            (u32)st->block[st->pos + 3];
    st->pos += 4;
    return v;
}

// Rejection sampling, matching the reference exactly — the bias it avoids is
// negligible statistically but the *sequence* has to be identical.
SW_DEVICE u32 sw_below(sw_stream* st, u32 n) {
    u32 limit = 0xffffffffu - (0xffffffffu % n) - (n - 1u);
    for (;;) {
        u32 v = sw_next_u32(st);
        if (v <= limit) return v % n;
    }
}

SW_DEVICE int sw_centered(sw_stream* st, int range) {
    return (int)sw_below(st, (u32)range * 2u + 1u) - range;
}

SW_DEVICE void sw_shuffle(sw_stream* st, u32* v, u32 len) {
    for (u32 i = len - 1; i >= 1; i--) {
        u32 j = sw_below(st, i + 1u);
        u32 t = v[i];
        v[i] = v[j];
        v[j] = t;
    }
}

// ---------------------------------------------------------------- the dataset
//
// Rows are stored flat so a kernel can walk them without pointer chasing:
//   row_off[k]..row_off[k+1]  indexes into bits[]
//   value[k]                  the measurement, Q16

struct sw_data {
    const u32* row_off;
    const u32* bits;
    const int* value;
    u32 n_rows;
};

// ---------------------------------------------------------------- training
//
// w1 is [n_in][hidden] row-major, so threads reading w1[i * H + j] for
// consecutive j are coalesced.

SW_DEVICE int sw_hidden(const sw_w1* w1, const int* b1, const u32* bits, u32 n_bits, u32 j) {
    long long acc = b1[j];
    for (u32 t = 0; t < n_bits; t++) acc += w1[bits[t] * SW_HIDDEN + j];
    if (acc < 0) acc = 0;
    if (acc > 2147483647LL) acc = 2147483647LL;
    return (int)acc;
}

// One block trains one nano. `scratch` is shared: hv[SW_HIDDEN] then the error.
// Every thread must call this; it synchronises internally.
SW_DEVICE void sw_train_nano(const sw_data* d, const u8 seed[32], u32 steps, u32 lr_shift, int init_range,
                             sw_w1* w1, int* b1, int* w2, int* b2, u32* order, int* hv, long long* err, u32 tid,
                             u32 nthreads) {
    // Initialisation runs in the reference's order, so one thread does it.
    if (tid == 0) {
        sw_stream st;
        sw_stream_init(&st, "MATTER/INIT", seed);
        for (u32 k = 0; k < SW_N_IN * SW_HIDDEN; k++) w1[k] = (sw_w1)sw_centered(&st, init_range);
        for (u32 k = 0; k < SW_HIDDEN; k++) b1[k] = sw_centered(&st, init_range);
        for (u32 k = 0; k < SW_HIDDEN; k++) w2[k] = sw_centered(&st, init_range);
        *b2 = 0;
        for (u32 k = 0; k < d->n_rows; k++) order[k] = k;
    }
    SW_SYNC();

    sw_stream shuf;
    sw_stream_init(&shuf, "MATTER/ORDER", seed);
    if (tid == 0) sw_shuffle(&shuf, order, d->n_rows);
    SW_SYNC();

    const u32 n = d->n_rows;
    for (u32 step = 0; step < steps; step++) {
        u32 pos = step % n;
        if (pos == 0 && step > 0) {
            if (tid == 0) sw_shuffle(&shuf, order, n);
            SW_SYNC();
        }
        u32 r = order[pos];
        const u32* bits = d->bits + d->row_off[r];
        u32 n_bits = d->row_off[r + 1] - d->row_off[r];

        // Forward: thread j owns hidden unit j.
        for (u32 j = tid; j < SW_HIDDEN; j += nthreads) hv[j] = sw_hidden(w1, b1, bits, n_bits, j);
        SW_SYNC();

        // The output sum is serial and in index order, because the reference's
        // order is part of consensus.
        if (tid == 0) {
            long long y = *b2;
            for (u32 j = 0; j < SW_HIDDEN; j++) y += sw_asr((long long)w2[j] * (long long)hv[j], SW_SHIFT);
            long long e = y - (long long)d->value[r];
            if (e > SW_MAX_ERR) e = SW_MAX_ERR;
            if (e < -SW_MAX_ERR) e = -SW_MAX_ERR;
            *err = e;
        }
        SW_SYNC();

        long long e = *err;
        if (e == 0) continue;

        // Backward: per-j and independent, so it parallelises exactly.
        for (u32 j = tid; j < SW_HIDDEN; j += nthreads) {
            long long g2 = sw_asr(e * (long long)hv[j], SW_SHIFT);
            w2[j] = sw_sub_shift(w2[j], g2, lr_shift);
            if (hv[j] > 0) {
                long long dh = sw_asr(e * (long long)w2[j], SW_SHIFT);
                if (dh != 0) {
                    for (u32 t = 0; t < n_bits; t++) {
                        u32 k = bits[t] * SW_HIDDEN + j;
                        w1[k] = sw_sub_shift_w1(w1[k], dh, lr_shift);
                    }
                    b1[j] = sw_sub_shift(b1[j], dh, lr_shift);
                }
            }
        }
        if (tid == 0) *b2 = sw_sub_shift(*b2, e, lr_shift);
        SW_SYNC();
    }
}

// ---------------------------------------------------------------- weights hash

SW_DEVICE void sw_put_i16_be(sh_shake* s, sw_w1 v) {
    u32 u = (u32)(unsigned short)v;
    sh_shake_byte(s, (u8)(u >> 8));
    sh_shake_byte(s, (u8)u);
}

SW_DEVICE void sw_put_i32_be(sh_shake* s, int v) {
    u32 u = (u32)v;
    sh_shake_byte(s, (u8)(u >> 24));
    sh_shake_byte(s, (u8)(u >> 16));
    sh_shake_byte(s, (u8)(u >> 8));
    sh_shake_byte(s, (u8)u);
}

// SHAKE256("MATTER/WEIGHTS" ‖ n_in ‖ n_hidden ‖ w1 ‖ b1 ‖ w2 ‖ b2) — the proof.
SW_DEVICE void sw_weights_hash(const sw_w1* w1, const int* b1, const int* w2, int b2, u8 out[32]) {
    sw_tag_ctx c;
    sw_tag_begin(&c, "MATTER/WEIGHTS");
    sw_put_i32_be(&c.s, SW_N_IN);
    sw_put_i32_be(&c.s, SW_HIDDEN);
    for (u32 k = 0; k < SW_N_IN * SW_HIDDEN; k++) sw_put_i16_be(&c.s, w1[k]);
    for (u32 k = 0; k < SW_HIDDEN; k++) sw_put_i32_be(&c.s, b1[k]);
    for (u32 k = 0; k < SW_HIDDEN; k++) sw_put_i32_be(&c.s, w2[k]);
    sw_put_i32_be(&c.s, b2);
    sw_tag_end(&c, out);
}

// Predicted value in Q16, for a released nano doing inference.
SW_DEVICE int sw_predict(const sw_w1* w1, const int* b1, const int* w2, int b2, const u32* bits, u32 n_bits) {
    long long acc = b2;
    for (u32 j = 0; j < SW_HIDDEN; j++) {
        int h = sw_hidden(w1, b1, bits, n_bits, j);
        acc += sw_asr((long long)w2[j] * (long long)h, SW_SHIFT);
    }
    if (acc > 2147483647LL) acc = 2147483647LL;
    if (acc < -2147483648LL) acc = -2147483648LL;
    return (int)acc;
}
