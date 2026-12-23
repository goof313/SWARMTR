//! NVIDIA backend: compile the kernel to native code for the installed GPU.

use std::ffi::{CStr, CString, c_char};

use cudarc::nvrtc::{result as nvrtc, sys as nvrtc_sys};

pub type Result<T> = std::result::Result<T, String>;

/// Run `f`, turning a library-loading panic inside cudarc into a plain error, so
/// a machine with no CUDA installed gets a sentence rather than a backtrace.
fn quiet<T>(f: impl FnOnce() -> T + std::panic::UnwindSafe) -> std::result::Result<T, ()> {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(f);
    std::panic::set_hook(prev);
    r.map_err(|_| ())
}

/// Compile to a native CUBIN for `sm_{major}{minor}`. Native code loads on any
/// driver new enough for the card, so no PTX JIT step is needed at startup.
pub fn compile_cubin(src: &str, cc: (i32, i32)) -> Result<Vec<u8>> {
    let csrc = CString::new(src).unwrap();
    let missing = "the NVRTC library is missing. Keep the nvrtc files that came in the download next to swarmtr.";
    let prog = match quiet(|| nvrtc::create_program(&csrc, None)) {
        Err(()) => return Err(missing.into()),
        Ok(r) => r.map_err(|e| format!("NVRTC error: {e:?}"))?,
    };
    let opts = vec![format!("--gpu-architecture=sm_{}{}", cc.0, cc.1), "-std=c++17".to_string()];
    unsafe {
        if let Err(e) = nvrtc::compile_program(prog, &opts) {
            let log = nvrtc::get_program_log(prog).unwrap_or_default();
            let log = CStr::from_ptr(log.as_ptr()).to_string_lossy().into_owned();
            let _ = nvrtc::destroy_program(prog);
            return Err(format!("kernel compile failed for sm_{}{} ({e:?}):\n{log}", cc.0, cc.1));
        }
        let mut size = 0usize;
        nvrtc_sys::nvrtcGetCUBINSize(prog, &mut size).result().map_err(|e| format!("{e:?}"))?;
        let mut buf = vec![0u8; size];
        nvrtc_sys::nvrtcGetCUBIN(prog, buf.as_mut_ptr() as *mut c_char).result().map_err(|e| format!("{e:?}"))?;
        let _ = nvrtc::destroy_program(prog);
        Ok(buf)
    }
}

// ---------------------------------------------------------------- devices

use cudarc::driver::sys::CUdevice_attribute as Attr;
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use matter_train::Dataset;
use std::sync::Arc;

use crate::job;
use matter_train::VAL_PAIRS;
use crate::kernel::{cuda_source, HIDDEN, TAIL_LEN, TRACE_WORDS, W1_LEN};

fn derr<E: std::fmt::Debug>(e: E) -> String {
    format!("{e:?}")
}

pub fn device_count() -> Result<usize> {
    match quiet(CudaContext::device_count) {
        Err(()) => Err("NVIDIA driver not found. Install a current NVIDIA driver (AMD support comes later).".into()),
        Ok(Err(e)) => Err(format!("NVIDIA driver is not working ({e:?}). Try updating or reinstalling it.")),
        Ok(Ok(n)) => Ok(n as usize),
    }
}

/// What one nano reported about its stages, read back from the card.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct GpuTrace {
    /// Rows held out of pass one.
    pub n_val: u32,
    /// Pairs the stopping rule judged on.
    pub n_pairs: u32,
    /// The length pass two was run for.
    pub best_steps: u32,
    /// `(steps so far, concordance)` at every evaluation, in order.
    pub evals: Vec<(u32, i32)>,
}

pub struct Gpu {
    pub name: String,
    pub cc: (i32, i32),
    pub total_mem: usize,
    pub sms: u32,
    pub pci_bus: i32,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    train_fn: Option<CudaFunction>,
    pub last_compile_secs: f64,
    /// Raw trace words from the last batch, SW_TRACE_WORDS per nano.
    last_trace: Vec<u32>,
}

impl Gpu {
    pub fn open(ordinal: usize) -> Result<Self> {
        let ctx = CudaContext::new(ordinal).map_err(derr)?;
        let stream = ctx.default_stream();
        let attr = |a| ctx.attribute(a).unwrap_or(0);
        Ok(Gpu {
            name: ctx.name().unwrap_or_else(|_| "NVIDIA GPU".into()),
            cc: ctx.compute_capability().map_err(derr)?,
            total_mem: ctx.total_mem().unwrap_or(0),
            sms: attr(Attr::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) as u32,
            pci_bus: attr(Attr::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID),
            ctx,
            stream,
            train_fn: None,
            last_compile_secs: 0.0,
            last_trace: Vec::new(),
        })
    }

    pub fn free_mem(&self) -> usize {
        self.ctx.mem_get_info().map(|(f, _)| f).unwrap_or(0)
    }

    /// Compile the kernel for this exact GPU. Done once per run.
    pub fn prepare(&mut self) -> Result<()> {
        if self.train_fn.is_some() {
            return Ok(());
        }
        let t = std::time::Instant::now();
        let cubin = compile_cubin(&cuda_source(), self.cc)?;
        self.last_compile_secs = t.elapsed().as_secs_f64();
        let module = self.ctx.load_module(Ptx::from_binary(cubin)).map_err(derr)?;
        self.train_fn = Some(module.load_function("sw_train_batch").map_err(derr)?);
        Ok(())
    }

    /// How many nanos can be trained at once, given this card's memory.
    /// Each needs its weights plus a shuffle buffer of one u32 per row.
    pub fn max_batch(&self, n_rows: usize) -> u32 {
        // Weights, the narrow layer, the hash, and the scratch the validated
        // schedule needs: a permutation, a visit order and the validation pairs.
        // Understating this is how a rig runs the card out of memory mid-batch.
        let scratch = (2 * n_rows + 2 * VAL_PAIRS) * 4;
        let per_nano = W1_LEN * 2 + TAIL_LEN * 4 + scratch + 32;
        let usable = self.free_mem().saturating_sub(256 << 20);
        ((usable / per_nano.max(1)).max(1) as u32).min(4096)
    }

    /// Train one batch of nanos and return their weights hashes, in seed order.
    /// This is the mining inner loop and the self-test at once.
    /// What each nano reported about its stages in the last batch, if anything.
    ///
    /// Returns `(n_val, n_pairs, best_steps, evals)` per nano, where `evals` is
    /// `(step, score)` for every evaluation the stopping rule made. Compared
    /// against the reference's own trace, the first field that differs says
    /// which stage parted company — rather than a final hash, which says only
    /// that two implementations disagree somewhere in twenty-four thousand
    /// steps. That ambiguity cost an evening of looking for a CUDA bug in a
    /// kernel that did not have one.
    pub fn traces(&self) -> Vec<GpuTrace> {
        let (per_nano, _) = self.last_trace.as_chunks::<TRACE_WORDS>();
        per_nano
            .iter()
            .map(|t| GpuTrace {
                n_val: t[0],
                n_pairs: t[1],
                best_steps: t[2],
                evals: (0..t[3].min(64) as usize).map(|k| (t[4 + 2 * k], t[5 + 2 * k] as i32)).collect(),
            })
            .collect()
    }

    pub fn train_batch(&mut self, data: &Dataset, seeds: &[[u8; 32]], hp: &matter_train::HParams) -> Result<Vec<[u8; 32]>> {
        self.prepare()?;
        let f = self.train_fn.clone().unwrap();
        let n = seeds.len() as u32;
        if n == 0 {
            return Ok(Vec::new());
        }
        let (row_off, bits, value) = job::arrays(data);
        let n_rows = data.rows.len() as u32;

        let d_off = self.stream.clone_htod(&row_off).map_err(derr)?;
        let d_bits = self.stream.clone_htod(&bits).map_err(derr)?;
        let d_val = self.stream.clone_htod(&value).map_err(derr)?;
        let flat: Vec<u8> = seeds.iter().flatten().copied().collect();
        let d_seeds = self.stream.clone_htod(&flat).map_err(derr)?;
        let mut d_w = self.stream.alloc_zeros::<i16>(W1_LEN * n as usize).map_err(derr)?;
        let mut d_tail = self.stream.alloc_zeros::<i32>(TAIL_LEN * n as usize).map_err(derr)?;
        // Scratch per nano: a permutation for the validation split, a visit
        // order, and the pairs the stopping rule judges on. Must match
        // SW_SCRATCH_WORDS in the kernel.
        let scratch_words = 2 * n_rows as usize + 2 * VAL_PAIRS;
        let mut d_scratch = self.stream.alloc_zeros::<u32>(scratch_words * n as usize).map_err(derr)?;
        let mut d_hash = self.stream.alloc_zeros::<u8>(32 * n as usize).map_err(derr)?;

        // The resolved ceiling, exactly as the reference and the job encoder
        // resolve it. Passing hp.steps here sends the cards a different schedule
        // from the one every node verifies against, and they are then rejected
        // for training the wrong length — which is what happened: the ceiling
        // moved from a fixed count to one scaled by dataset, job::encode was
        // taught to resolve it and this launch was not. --emu-check reads the
        // job file, so it exercised the encoder and never this, and six working
        // cards failed a check that had just passed on CPU.
        let steps = matter_train::resolved_steps(hp, n_rows as usize);
        // Per nano, written only when something is tracing; see SW_TRACE_WORDS.
        let mut d_trace = self.stream.alloc_zeros::<u32>(TRACE_WORDS * n as usize).map_err(derr)?;

        let cfg = LaunchConfig { grid_dim: (n, 1, 1), block_dim: (HIDDEN, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(&d_off)
                .arg(&d_bits)
                .arg(&d_val)
                .arg(&n_rows)
                .arg(&d_seeds)
                .arg(&steps)
                .arg(&hp.lr_shift)
                .arg(&hp.init_range)
                .arg(&hp.val_shift)
                .arg(&hp.eval_every)
                .arg(&hp.decay_shift)
                .arg(&hp.decay_every)
                .arg(&mut d_w)
                .arg(&mut d_tail)
                .arg(&mut d_scratch)
                .arg(&mut d_hash)
                .arg(&mut d_trace)
                .arg(&n)
                .launch(cfg)
                .map_err(derr)?;
        }
        self.stream.synchronize().map_err(derr)?;
        // Kept for the caller to read if it is comparing stages; the kernel only
        // writes it when a trace was asked for, so this is zeros otherwise.
        self.last_trace = self.stream.clone_dtoh(&d_trace).map_err(derr)?;
        let raw = self.stream.clone_dtoh(&d_hash).map_err(derr)?;
        let (hashes, _) = raw.as_chunks::<32>();
        Ok(hashes.to_vec())
    }
}
