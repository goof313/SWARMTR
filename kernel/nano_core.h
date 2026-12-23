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

// Divide by a power of two, rounding to nearest and symmetrically about zero.
//
// sw_asr rounds toward negative infinity. That is deterministic, which is what
// consensus needs, but it is not symmetric: at lr_shift 9 a gradient of +1
// shifts to 0 and moves nothing, while -1 shifts to -1 and moves a weight a
// whole unit. Every sub-quantum negative gradient then nudges its weight one way
// and every positive one is discarded, and across millions of updates the weight
// matrix ratchets until the nano stops responding to its labels altogether. The
// reference trainer was corrected for this, so the kernel must be too, or every
// nano it produces hashes differently and every block it finds is rejected.
SW_DEVICE long long sw_shr_round(long long v, u32 shift) {
    if (shift == 0) return v;
    long long half = 1LL << (shift - 1);
    return v >= 0 ? sw_asr(v + half, shift) : -sw_asr(half - v, shift);
}

SW_DEVICE int sw_sub_shift(int v, long long g, u32 shift) {
    long long r = (long long)v - sw_shr_round(g, shift);
    if (r > 2147483647LL) r = 2147483647LL;
    if (r < -2147483648LL) r = -2147483648LL;
    return (int)r;
}

// The same, clamped to int16. Trained weights sit far inside this range, so the
// clamp is a guard, but it must saturate identically everywhere rather than wrap.
SW_DEVICE sw_w1 sw_sub_shift_w1(sw_w1 v, long long g, u32 shift) {
    long long r = (long long)v - sw_shr_round(g, shift);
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

// One hidden unit, post-ReLU, summed over set bits in ascending order — that
// fixed order is part of consensus. `j` is the lane's own unit; `b1` points at
// that lane's bias (a single value when lane-owned, an array when not).
SW_DEVICE int sw_hidden(const sw_w1* w1, const int* b1, const u32* bits, u32 n_bits, u32 j) {
    long long acc = b1[0];
    for (u32 t = 0; t < n_bits; t++) acc += w1[bits[t] * SW_HIDDEN + j];
    if (acc < 0) acc = 0;
    if (acc > 2147483647LL) acc = 2147483647LL;
    return (int)acc;
}

#ifdef SW_DEBUG_SCORES
// Only compiled for the CPU equivalence test, so a disagreement between the
// kernel and the reference can be located at the evaluation that caused it.
void sw_dbg_score(unsigned step, int score, unsigned n_pairs);
#endif

// Defined below, after the hash helpers.
SW_DEVICE void sw_weights_hash(const sw_w1* w1, const int* b1, const int* w2, int b2, u8 out[32]);
SW_DEVICE int sw_predict(const sw_w1* w1, const int* b1, const int* w2, int b2, const u32* bits, u32 n_bits);

// Trains one nano. Must be called by exactly SW_HIDDEN threads of one warp.
//
// Only the input layer is in shared memory, and it is exactly 32 KB. Everything
// else — the second layer, the biases, the hidden vector, the error — lives in
// the lanes' registers and moves between them by warp shuffle. That is not a
// micro-optimisation: 32,768 bytes lets a Turing SM hold two nanos instead of
// one (64 KB of shared memory per SM), and being inside a single warp replaces
// every barrier with warp-synchronous execution.
//
// `w1` is shared, `order` and `out_*` are global. Lane j owns hidden unit j.
// How many validation pairs the stopping rule judges on. Must match
// matter_train::VAL_PAIRS.
#define SW_VAL_PAIRS 2048u

// Scratch words each nano needs, beyond the weights: a permutation for the
// validation split, a visit order, and the pairs.
#define SW_SCRATCH_WORDS(n_rows) (2u * (n_rows) + 2u * SW_VAL_PAIRS)

// Words of trace a nano may write, when one is asked for.
//
//   [0] rows held out of pass one
//   [1] pairs the stopping rule judges on
//   [2] length pass two was run for
//   [3] how many evaluations were recorded
//   [4 + 2k] step of evaluation k, [5 + 2k] its score, as a signed int
//
// Nothing in consensus reads this. It exists so a card that disagrees with the
// reference can be compared a stage at a time rather than only at the final
// hash, which says that two implementations differ and nothing about where.
#define SW_TRACE_WORDS 132u
#define SW_TRACE_EVALS 64u

// Initial weights for a seed. Pass two restarts from exactly here, so this is
// called twice and must give the same answer both times.
SW_DEVICE void sw_init_nano(const u8 seed[32], int init_range, sw_w1* w1, int* my_b1, int* my_w2, int* b2, u32 tid) {
    *my_b1 = 0;
    *my_w2 = 0;
    *b2 = 0;
    if (tid == 0) {
        sw_stream st;
        sw_stream_init(&st, "MATTER/INIT", seed);
        for (u32 k = 0; k < SW_N_IN * SW_HIDDEN; k++) w1[k] = (sw_w1)sw_centered(&st, init_range);
        // b1 then w2, in the reference's order. Lane 0 draws each value and
        // hands it to the lane that owns it.
        for (u32 j = 0; j < SW_HIDDEN; j++) {
            int v = sw_centered(&st, init_range);
            v = SW_SHFL(v, 0);
            if (tid == j) *my_b1 = v;
        }
        for (u32 j = 0; j < SW_HIDDEN; j++) {
            int v = sw_centered(&st, init_range);
            v = SW_SHFL(v, 0);
            if (tid == j) *my_w2 = v;
        }
    } else {
        // The other lanes must take part in every shuffle lane 0 issues.
        for (u32 j = 0; j < SW_HIDDEN; j++) {
            int v = SW_SHFL(0, 0);
            if (tid == j) *my_b1 = v;
        }
        for (u32 j = 0; j < SW_HIDDEN; j++) {
            int v = SW_SHFL(0, 0);
            if (tid == j) *my_w2 = v;
        }
    }
    SW_SYNC();
}

// Pairs of validation rows whose scored values differ, chosen from the seed.
//
// Fixed before training starts, so every evaluation answers the same question.
// Pairs with equal values are skipped: they cannot be got right or wrong.
SW_DEVICE u32 sw_val_pairs(const sw_data* d, const u32* val, u32 n_val, const u8 seed[32], u32* out, u32 want) {
    if (n_val < 2) return 0;
    sw_stream st;
    sw_stream_init(&st, "MATTER/VALPAIRS", seed);
    u32 got = 0;
    for (u32 tries = 0; tries < want * 4 && got < want; tries++) {
        u32 a = val[sw_below(&st, n_val)];
        u32 b = val[sw_below(&st, n_val)];
        if (a == b) continue;
        if (d->value[a] == d->value[b]) continue;
        out[2 * got] = a;
        out[2 * got + 1] = b;
        got++;
    }
    return got;
}

// How many of those pairs the model puts in the right order, as concordant
// minus discordant.
//
// This is Kendall's tau over a fixed sample, and it is what the rule stops on
// because the exact rank correlation cannot be computed here: that needs a sort
// and 128-bit arithmetic with an integer square root, per nano per evaluation,
// while a nano's weights never leave shared memory. Counting ordered pairs needs
// a comparison.
//
// Each lane takes every sixteenth pair and predicts both rows itself, in the
// reference's own order, so no lane depends on another mid-prediction. A tie in
// the prediction counts as neither: a model emitting one constant would
// otherwise look perfect and the rule would stop there.
SW_DEVICE int sw_concordance(const sw_data* d, const sw_w1* w1, int my_b1, int my_w2, int b2, const u32* pairs,
                             u32 n_pairs, u32 tid) {
    // Materialise the narrow layer so every lane can predict on its own.
    int b1v[SW_HIDDEN], w2v[SW_HIDDEN];
    for (u32 j = 0; j < SW_HIDDEN; j++) {
        b1v[j] = SW_SHFL(my_b1, j);
        w2v[j] = SW_SHFL(my_w2, j);
    }

    int net = 0;
    for (u32 i = tid; i < n_pairs; i += SW_HIDDEN) {
        u32 a = pairs[2 * i], b = pairs[2 * i + 1];
        int pa = sw_predict(w1, b1v, w2v, b2, d->bits + d->row_off[a], d->row_off[a + 1] - d->row_off[a]);
        int pb = sw_predict(w1, b1v, w2v, b2, d->bits + d->row_off[b], d->row_off[b + 1] - d->row_off[b]);
        long long dp = (long long)pa - (long long)pb;
        long long dt = (long long)d->value[a] - (long long)d->value[b];
        if (dp == 0) continue;
        net += ((dp > 0) == (dt > 0)) ? 1 : -1;
    }
    // Total across lanes. At most SW_VAL_PAIRS either way, so this stays in int.
    int total = 0;
    for (u32 j = 0; j < SW_HIDDEN; j++) total += SW_SHFL(net, j);
    return total;
}

// Train for `steps` samples drawn from `idx`.
//
// With `pairs` given, the weights are scored against them every `eval_every`
// steps and the best-scoring length is written to `best_steps`. Nothing is
// snapshotted: a second copy of the input layer would double the 32 KB and push
// the nano out of shared memory, so the pass records a step count, not a model.
SW_DEVICE void sw_run_span(const sw_data* d, const u8 seed[32], u32 steps, u32 lr_shift, u32 decay_shift,
                           u32 decay_every, sw_w1* w1, int* io_b1, int* io_w2, int* io_b2, const u32* idx, u32 idx_len,
                           u32* order, u32 tid, const u32* pairs, u32 n_pairs, u32 eval_every, int* best_score,
                           u32* best_steps, u32* trace) {
    if (idx_len == 0) return;
    int my_b1 = *io_b1, my_w2 = *io_w2, b2 = *io_b2;

    sw_stream shuf;
    sw_stream_init(&shuf, "MATTER/ORDER", seed);
    if (tid == 0) {
        for (u32 k = 0; k < idx_len; k++) order[k] = k;
        sw_shuffle(&shuf, order, idx_len);
    }
    SW_SYNC();

    for (u32 step = 0; step < steps; step++) {
        u32 pos = step % idx_len;
        if (pos == 0 && step > 0) {
            if (tid == 0) sw_shuffle(&shuf, order, idx_len);
            SW_SYNC();
        }
        u32 r = idx[order[pos]];
        const u32* bits = d->bits + d->row_off[r];
        u32 n_bits = d->row_off[r + 1] - d->row_off[r];

        int my_hv = sw_hidden(w1, &my_b1, bits, n_bits, tid);

        // The output sum is serial and in lane order, because the reference's
        // order is part of consensus. A tree reduction would be faster and give
        // a different answer.
        long long e = 0;
        {
            long long y = b2;
            SW_UNROLL
            for (u32 j = 0; j < SW_HIDDEN; j++) {
                int hj = SW_SHFL(my_hv, j);
                int wj = SW_SHFL(my_w2, j);
                y += sw_asr((long long)wj * (long long)hj, SW_SHIFT);
            }
            e = y - (long long)d->value[r];
            if (e > SW_MAX_ERR) e = SW_MAX_ERR;
            if (e < -SW_MAX_ERR) e = -SW_MAX_ERR;
        }

        if (e != 0) {
            // Backward: per-lane and independent, so it parallelises exactly.
            long long g2 = sw_shr_round(e * (long long)my_hv, SW_SHIFT);
            my_w2 = sw_sub_shift(my_w2, g2, lr_shift);
            if (my_hv > 0) {
                long long dh = sw_shr_round(e * (long long)my_w2, SW_SHIFT);
                if (dh != 0) {
                    for (u32 t = 0; t < n_bits; t++) {
                        u32 k = bits[t] * SW_HIDDEN + tid;
                        w1[k] = sw_sub_shift_w1(w1[k], dh, lr_shift);
                    }
                    my_b1 = sw_sub_shift(my_b1, dh, lr_shift);
                }
            }
            b2 = sw_sub_shift(b2, e, lr_shift);
        }
        SW_SYNC();

        // Decay pulls every weight toward zero by a fixed fraction. A bit seen
        // once keeps whatever value fitted that one row unless something pulls
        // it back. Elementwise, so splitting it by column across lanes gives the
        // reference's answer.
        if (decay_shift > 0 && decay_every > 0 && (step + 1) % decay_every == 0) {
            for (u32 i = 0; i < SW_N_IN; i++) {
                u32 k = i * SW_HIDDEN + tid;
                w1[k] = (sw_w1)((long long)w1[k] - sw_shr_round((long long)w1[k], decay_shift));
            }
            my_w2 = (int)((long long)my_w2 - sw_shr_round((long long)my_w2, decay_shift));
            SW_SYNC();
        }

        if (n_pairs > 0 && eval_every > 0 && (step + 1) % eval_every == 0) {
            int score = sw_concordance(d, w1, my_b1, my_w2, b2, pairs, n_pairs, tid);
#ifdef SW_DEBUG_SCORES
            if (tid == 0) sw_dbg_score(step + 1, score, n_pairs);
#endif
            if (trace != 0 && tid == 0) {
                u32 k = trace[3];
                if (k < SW_TRACE_EVALS) {
                    trace[4 + 2 * k] = step + 1;
                    trace[5 + 2 * k] = (u32)score;
                    trace[3] = k + 1;
                }
            }
            if (score > *best_score) {
                *best_score = score;
                *best_steps = step + 1;
            }
            SW_SYNC();
        }
    }

    *io_b1 = my_b1;
    *io_w2 = my_w2;
    *io_b2 = b2;
}

// Train one nano, and write out its narrow layer and weights hash.
//
// `w1` is shared, `scratch` and `out_*` are global. Lane j owns hidden unit j.
// `scratch` must hold SW_SCRATCH_WORDS(n_rows) words.
SW_DEVICE void sw_train_nano(const sw_data* d, const u8 seed[32], u32 steps, u32 lr_shift, int init_range,
                             u32 val_shift, u32 eval_every, u32 decay_shift, u32 decay_every, sw_w1* w1, u32* scratch,
                             u32 tid, u8 out_hash[32], int* out_tail, u32* trace) {
    u32* perm = scratch;
    u32* order = scratch + d->n_rows;
    u32* pairs = scratch + 2u * d->n_rows;

    int my_b1 = 0, my_w2 = 0, b2 = 0;

    // No validation slice: the original fixed-length schedule, unchanged.
    if (val_shift == 0) {
        if (tid == 0) {
            for (u32 k = 0; k < d->n_rows; k++) perm[k] = k;
        }
        SW_SYNC();
        sw_init_nano(seed, init_range, w1, &my_b1, &my_w2, &b2, tid);
        sw_run_span(d, seed, steps, lr_shift, decay_shift, decay_every, w1, &my_b1, &my_w2, &b2, perm, d->n_rows, order,
                    tid, 0, 0, 0, 0, 0, 0);
    } else {
        // Split the rows. The permutation comes from the nano seed, so every
        // node reproduces the same split and two nanos on one task split
        // differently — which is where the swarm's disagreement comes from.
        u32 n_val = d->n_rows >> val_shift;
        if (n_val < 1) n_val = 1;
        u32 n_pairs = 0;
        if (trace != 0 && tid == 0) {
            trace[0] = n_val;
            trace[2] = 0;
            trace[3] = 0;
        }
        if (tid == 0) {
            sw_stream split;
            sw_stream_init(&split, "MATTER/VALSPLIT", seed);
            for (u32 k = 0; k < d->n_rows; k++) perm[k] = k;
            sw_shuffle(&split, perm, d->n_rows);
            n_pairs = sw_val_pairs(d, perm, n_val, seed, pairs, SW_VAL_PAIRS);
        }
        n_pairs = (u32)SW_SHFL((int)n_pairs, 0);
        if (trace != 0 && tid == 0) trace[1] = n_pairs;
        SW_SYNC();

        if (d->n_rows <= n_val + 1) {
            // Nothing left to fit on; fall back to the plain schedule rather
            // than training on an empty set.
            if (tid == 0) {
                for (u32 k = 0; k < d->n_rows; k++) perm[k] = k;
            }
            SW_SYNC();
            sw_init_nano(seed, init_range, w1, &my_b1, &my_w2, &b2, tid);
            sw_run_span(d, seed, steps, lr_shift, decay_shift, decay_every, w1, &my_b1, &my_w2, &b2, perm, d->n_rows,
                        order, tid, 0, 0, 0, 0, 0, 0);
        } else {
            // Pass 1: train on the fit rows and ask the held-out pairs, every
            // eval_every steps, how a model this long does on rows it has never
            // seen. Remember the length that answered best.
            int best_score = -2147483647 - 1;
            u32 best_steps = eval_every > 0 ? eval_every : 1;
            sw_init_nano(seed, init_range, w1, &my_b1, &my_w2, &b2, tid);
            sw_run_span(d, seed, steps, lr_shift, decay_shift, decay_every, w1, &my_b1, &my_w2, &b2, perm + n_val,
                        d->n_rows - n_val, order, tid, pairs, n_pairs, eval_every, &best_score, &best_steps, trace);

            if (trace != 0 && tid == 0) trace[2] = best_steps;

            // Pass 2: start again from the same seed and train on every row,
            // the validation slice included, for exactly the length that
            // validated best. One more pass, and it keeps the final model
            // fitted on all the data.
            if (tid == 0) {
                for (u32 k = 0; k < d->n_rows; k++) perm[k] = k;
            }
            SW_SYNC();
            sw_init_nano(seed, init_range, w1, &my_b1, &my_w2, &b2, tid);
            sw_run_span(d, seed, best_steps, lr_shift, decay_shift, decay_every, w1, &my_b1, &my_w2, &b2, perm,
                        d->n_rows, order, tid, 0, 0, 0, 0, 0, 0);
        }
    }

    // Write the narrow layer out, one entry per lane.
    out_tail[tid] = my_b1;
    out_tail[SW_HIDDEN + tid] = my_w2;
    if (tid == 0) out_tail[2 * SW_HIDDEN] = b2;
    SW_SYNC();
    if (tid == 0) sw_weights_hash(w1, out_tail, out_tail + SW_HIDDEN, b2, out_hash);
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
        int h = sw_hidden(w1, b1 + j, bits, n_bits, j);
        acc += sw_asr((long long)w2[j] * (long long)h, SW_SHIFT);
    }
    if (acc > 2147483647LL) acc = 2147483647LL;
    if (acc < -2147483648LL) acc = -2147483648LL;
    return (int)acc;
}
