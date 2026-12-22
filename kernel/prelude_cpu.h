// CPU prelude, so the kernel core can be compiled and checked without a GPU.
//
// nano_core.h is written as SPMD code: sixteen lanes run it together, one per
// hidden unit, and they meet at SW_SYNC and exchange values with SW_SHFL. The
// honest way to run that on a CPU is to run sixteen real threads and give them a
// real barrier, so the same source file is compiled here as NVRTC compiles for
// the card.
//
// It is slow — two barriers per shuffle — and that is fine. This exists to prove
// the kernel agrees with the reference trainer bit for bit, and a disagreement
// shows up in a hundred steps as surely as in a hundred thousand. Before this,
// a change to the kernel could only be checked by physically running it on a
// card, and a consensus kernel that quietly disagrees with the reference does
// not fail loudly: it mines blocks that every node rejects.
#include <pthread.h>
#include <stdint.h>
#include <string.h>

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

#define SW_DEVICE static inline
#define SW_NOINLINE static
#define SW_UNROLL
#define SW_CONST static const

#define SW_LANES 16

extern __thread int sw_lane;
extern pthread_barrier_t sw_barrier;
extern int sw_shfl_slot[SW_LANES];

#define SW_SYNC() pthread_barrier_wait(&sw_barrier)

// Publish, wait for everyone to publish, read, then wait again so no lane
// overwrites a slot another lane has not read yet.
static inline int sw_shfl_impl(int v, int src) {
    sw_shfl_slot[sw_lane] = v;
    pthread_barrier_wait(&sw_barrier);
    int got = sw_shfl_slot[src];
    pthread_barrier_wait(&sw_barrier);
    return got;
}
#define SW_SHFL(v, src) sw_shfl_impl((v), (int)(src))
