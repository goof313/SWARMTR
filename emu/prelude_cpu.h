// Host prelude: compiles the same kernel source for the CPU emulator.
#include <barrier>
#include <cstdint>
#include <thread>
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#define SW_DEVICE static inline
#define SW_NOINLINE static
#define SW_UNROLL
#define SW_CONST static const

// One barrier and one slot array stand in for warp-synchronous execution.
// The emulated block must have exactly 16 lanes, as the GPU block does.
extern std::barrier<>* sw_emu_bar;
extern int sw_emu_slots[16];
extern thread_local u32 sw_emu_lane;
#define SW_SYNC() (sw_emu_bar->arrive_and_wait())
static inline int sw_emu_shfl(int v, u32 src) {
    sw_emu_slots[sw_emu_lane] = v;
    sw_emu_bar->arrive_and_wait();
    int r = sw_emu_slots[src];
    sw_emu_bar->arrive_and_wait();
    return r;
}
#define SW_SHFL(v, src) sw_emu_shfl((v), (u32)(src))
