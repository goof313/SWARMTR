// GPU prelude (compiled by NVRTC at runtime).
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

#define SW_DEVICE __device__ __forceinline__
#define SW_NOINLINE __device__ __noinline__
#define SW_UNROLL _Pragma("unroll")
#define SW_CONST __constant__ const
// The block is one half-warp, so warp-synchronous execution replaces barriers.
#define SW_LANES 0x0000ffffu
#define SW_SYNC() __syncwarp(SW_LANES)
#define SW_SHFL(v, src) __shfl_sync(SW_LANES, (v), (int)(src), 16)
