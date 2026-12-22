// CPU entry point: trains one nano with sixteen threads, as one block would.
#include <cstdlib>

__thread int sw_lane;
pthread_barrier_t sw_barrier;
int sw_shfl_slot[SW_LANES];

typedef struct {
    const sw_data* d;
    const u8* seed;
    u32 steps, lr_shift;
    int init_range;
    u32 val_shift, eval_every, decay_shift, decay_every;
    sw_w1* w1;
    u32* scratch;
    u8* hash;
    int* tail;
    int lane;
} sw_lane_args;

static void* sw_lane_main(void* raw) {
    sw_lane_args* a = (sw_lane_args*)raw;
    sw_lane = a->lane;
    sw_train_nano(a->d, a->seed, a->steps, a->lr_shift, a->init_range, a->val_shift, a->eval_every, a->decay_shift,
                  a->decay_every, a->w1, a->scratch, (u32)a->lane, a->hash, a->tail);
    return 0;
}

// Returns the weights hash, exactly as the kernel writes it.
int sw_emulate_nano(const u32* row_off, const u32* bits, const int* value, u32 n_rows, const u8 seed[32], u32 steps,
                    u32 lr_shift, int init_range, u32 val_shift, u32 eval_every, u32 decay_shift, u32 decay_every,
                    u8 out_hash[32], int out_tail[2 * SW_HIDDEN + 1], sw_w1* out_w1) {
    sw_data d;
    d.row_off = row_off;
    d.bits = bits;
    d.value = value;
    d.n_rows = n_rows;

    sw_w1* w1 = (sw_w1*)malloc(SW_W1_BYTES);
    u32* scratch = (u32*)malloc((u64)SW_SCRATCH_WORDS(n_rows) * sizeof(u32));
    if (!w1 || !scratch) return 1;

    if (pthread_barrier_init(&sw_barrier, 0, SW_LANES) != 0) return 2;
    pthread_t th[SW_LANES];
    sw_lane_args args[SW_LANES];
    for (int i = 0; i < SW_LANES; i++) {
        args[i] = (sw_lane_args){ &d,         seed,        steps,      lr_shift, init_range, val_shift,
                                  eval_every, decay_shift, decay_every, w1,       scratch,    out_hash,
                                  out_tail,   i };
        if (pthread_create(&th[i], 0, sw_lane_main, &args[i]) != 0) return 3;
    }
    for (int i = 0; i < SW_LANES; i++) pthread_join(th[i], 0);
    pthread_barrier_destroy(&sw_barrier);

    if (out_w1) memcpy(out_w1, w1, SW_W1_BYTES);
    free(w1);
    free(scratch);
    return 0;
}
