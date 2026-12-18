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

// One barrier shared by the emulated block's threads.
extern std::barrier<>* sw_emu_bar;
#define SW_SYNC() (sw_emu_bar->arrive_and_wait())
