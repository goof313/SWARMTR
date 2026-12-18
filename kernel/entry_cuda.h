// GPU entry points, appended after shake.h and nano_core.h.
//
// One block trains one nano, with the whole input layer held in shared memory.
// Block size is SW_HIDDEN threads: thread j owns hidden unit j, which makes the
// backward pass per-thread independent.

// Trains `count` nanos, one per block. Final weights are written out so the host
// can keep the ones worth keeping; the hash is taken from shared memory.
extern "C" __global__ void sw_train_batch(const u32* __restrict__ row_off, const u32* __restrict__ bits,
                                          const int* __restrict__ value, u32 n_rows, const u8* __restrict__ seeds,
                                          u32 steps, u32 lr_shift, int init_range, sw_w1* __restrict__ weights,
                                          int* __restrict__ tail, u32* __restrict__ order_scratch,
                                          u8* __restrict__ hashes, u32 count) {
    // 32 KB of weights plus the narrow second layer: the point of the shape.
    __shared__ sw_w1 w1[SW_N_IN * SW_HIDDEN];
    __shared__ int b1[SW_HIDDEN];
    __shared__ int w2[SW_HIDDEN];
    __shared__ int b2;
    __shared__ int hv[SW_HIDDEN];
    __shared__ long long err;

    u32 nano = blockIdx.x;
    if (nano >= count) return;

    sw_data d;
    d.row_off = row_off;
    d.bits = bits;
    d.value = value;
    d.n_rows = n_rows;

    sw_train_nano(&d, seeds + (u64)nano * 32, steps, lr_shift, init_range, w1, b1, w2, &b2,
                  order_scratch + (u64)nano * n_rows, hv, &err, threadIdx.x, blockDim.x);

    if (threadIdx.x == 0) sw_weights_hash(w1, b1, w2, b2, hashes + (u64)nano * 32);

    // Write the trained nano back: w1, then b1, w2 and b2 in a parallel array.
    sw_w1* out = weights + (u64)nano * SW_N_IN * SW_HIDDEN;
    for (u32 k = threadIdx.x; k < SW_N_IN * SW_HIDDEN; k += blockDim.x) out[k] = w1[k];
    int* t = tail + (u64)nano * (2 * SW_HIDDEN + 1);
    for (u32 j = threadIdx.x; j < SW_HIDDEN; j += blockDim.x) {
        t[j] = b1[j];
        t[SW_HIDDEN + j] = w2[j];
    }
    if (threadIdx.x == 0) t[2 * SW_HIDDEN] = b2;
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
