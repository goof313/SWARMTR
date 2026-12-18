//! CUDA source assembly. The kernel core is shared with the CPU emulator, so
//! what NVRTC compiles here is the same code the emulator proves correct.

pub const PRELUDE_CUDA: &str = include_str!("../kernel/prelude_cuda.h");
pub const SHAKE: &str = include_str!("../kernel/shake.h");
pub const NANO_CORE: &str = include_str!("../kernel/nano_core.h");
pub const ENTRY_CUDA: &str = include_str!("../kernel/entry_cuda.h");

pub fn cuda_source() -> String {
    format!("{PRELUDE_CUDA}\n{SHAKE}\n{NANO_CORE}\n{ENTRY_CUDA}")
}

/// Ints of weight storage per nano: w1 + b1 + w2 + b2.
pub const WEIGHTS_INTS: usize = 1024 * 64 + 64 + 64 + 1;
pub const HIDDEN: u32 = 64;
