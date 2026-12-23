//! CUDA source assembly. The kernel core is shared with the CPU emulator, so
//! what NVRTC compiles here is the same code the emulator proves correct.

pub const PRELUDE_CUDA: &str = include_str!("../kernel/prelude_cuda.h");
pub const SHAKE: &str = include_str!("../kernel/shake.h");
pub const NANO_CORE: &str = include_str!("../kernel/nano_core.h");
pub const ENTRY_CUDA: &str = include_str!("../kernel/entry_cuda.h");

pub fn cuda_source() -> String {
    format!("{PRELUDE_CUDA}\n{SHAKE}\n{NANO_CORE}\n{ENTRY_CUDA}")
}

pub const N_IN: usize = 1024;
pub const HIDDEN: u32 = 16;
/// int16 weights per nano: the 32 KB that fits in shared memory.
pub const W1_LEN: usize = N_IN * HIDDEN as usize;
/// The narrow second layer, as ints: b1, w2, b2.
pub const TAIL_LEN: usize = 2 * HIDDEN as usize + 1;
/// Words of trace a nano may write, when one is asked for. Must match
/// SW_TRACE_WORDS in kernel/nano_core.h.
pub const TRACE_WORDS: usize = 132;
