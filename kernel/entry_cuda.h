// GPU entry points, appended after shake.h and nano_core.h.

// Trains `count` nanos, one per block. Each nano's weights live in its own slice
// of `weights`, which is (n_in*H + H + H + 1) ints per nano.
extern "C" __global__ void sw_train_batch(const u32* __restrict__ row_off, const u32* __restrict__ bits,
                                          const int* __restrict__ value, u32 n_rows, const u8* __restrict__ seeds,
                                          u32 steps, u32 lr_shift, int init_range, int* __restrict__ weights,
                                          u32* __restrict__ order_scratch, u8* __restrict__ hashes, u32 count) {
    __shared__ int hv[SW_HIDDEN];
    __shared__ long long err;

    u32 nano = blockIdx.x;
    if (nano >= count) return;

    const u64 stride = (u64)SW_N_IN * SW_HIDDEN + SW_HIDDEN + SW_HIDDEN + 1;
    int* w1 = weights + nano * stride;
    int* b1 = w1 + SW_N_IN * SW_HIDDEN;
    int* w2 = b1 + SW_HIDDEN;
    int* b2 = w2 + SW_HIDDEN;

    sw_data d;
    d.row_off = row_off;
    d.bits = bits;
    d.value = value;
    d.n_rows = n_rows;

    sw_train_nano(&d, seeds + (u64)nano * 32, steps, lr_shift, init_range, w1, b1, w2, b2,
                  order_scratch + (u64)nano * n_rows, hv, &err, threadIdx.x, blockDim.x);

    if (threadIdx.x == 0) sw_weights_hash(w1, b1, w2, *b2, hashes + (u64)nano * 32);
}

// Predictions for a scored set, from an already-trained nano.
extern "C" __global__ void sw_predict_batch(const int* __restrict__ weights, const u32* __restrict__ row_off,
                                            const u32* __restrict__ bits, int* __restrict__ out, u32 n_rows) {
    u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_rows) return;
    const int* w1 = weights;
    const int* b1 = w1 + SW_N_IN * SW_HIDDEN;
    const int* w2 = b1 + SW_HIDDEN;
    out[k] = sw_predict(w1, b1, w2, w2[SW_HIDDEN], bits + row_off[k], row_off[k + 1] - row_off[k]);
}
