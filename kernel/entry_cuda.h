// GPU entry points, appended after shake.h and nano_core.h.
//
// One block trains one nano, with the whole input layer held in shared memory.
// Block size is SW_HIDDEN threads: thread j owns hidden unit j, which makes the
// backward pass per-thread independent.

// Trains `count` nanos, one per block. Final weights are written out so the host
// can keep the ones worth keeping; the hash is taken from shared memory.
extern "C" __global__ void sw_train_batch(const u32* __restrict__ row_off, const u32* __restrict__ bits,
                                          const int* __restrict__ value, u32 n_rows, const u8* __restrict__ seeds,
                                          u32 steps, u32 lr_shift, int init_range, u32 val_shift, u32 eval_every,
                                          u32 decay_shift, u32 decay_every, sw_w1* __restrict__ weights,
                                          int* __restrict__ tail, u32* __restrict__ scratch,
                                          u8* __restrict__ hashes, u32* __restrict__ trace, u32 count) {
    // Exactly 32 KB, and the only shared memory this kernel uses. Two of these
    // fit in a Turing SM's 64 KB; three in an Ampere SM's 100 KB.
    __shared__ sw_w1 w1[SW_N_IN * SW_HIDDEN];

    u32 nano = blockIdx.x;
    if (nano >= count) return;

    sw_data d;
    d.row_off = row_off;
    d.bits = bits;
    d.value = value;
    d.n_rows = n_rows;

    int* t = tail + (u64)nano * (2 * SW_HIDDEN + 1);
    sw_train_nano(&d, seeds + (u64)nano * 32, steps, lr_shift, init_range, val_shift, eval_every, decay_shift,
                  decay_every, w1, scratch + (u64)nano * SW_SCRATCH_WORDS(n_rows), threadIdx.x,
                  hashes + (u64)nano * 32, t, trace == 0 ? 0 : trace + (u64)nano * SW_TRACE_WORDS);

    // Keep the trained input layer so the host can use the nanos worth keeping.
    sw_w1* out = weights + (u64)nano * SW_N_IN * SW_HIDDEN;
    for (u32 k = threadIdx.x; k < SW_N_IN * SW_HIDDEN; k += blockDim.x) out[k] = w1[k];
}

// Predictions for a scored set, from an already-trained nano.
extern "C" __global__ void sw_predict_batch(const sw_w1* __restrict__ w1, const int* __restrict__ tail,
                                            const u32* __restrict__ row_off, const u32* __restrict__ bits,
                                            int* __restrict__ out, u32 n_rows) {
    u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_rows) return;
    out[k] = sw_predict(w1, tail, tail + SW_HIDDEN, tail[2 * SW_HIDDEN], bits + row_off[k],
                        row_off[k + 1] - row_off[k]);
}
