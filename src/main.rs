//! SWARMTR — the Matter Network miner.
//!
//! Mining is training: the GPU trains nanos, and a nano whose trained weights
//! hash below the target is a block. Everything the GPU produces must match the
//! CPU reference in goof313/matter-network bit for bit, so SWARMTR checks itself
//! against that reference before it will mine.

mod job;
mod kernel;

use std::time::Instant;

use matter_core::hash::{hex, tagged};
use matter_train::synth;
use matter_train::{hparams, Dataset, HParams, HP_DEFAULT};

const HELP: &str = "\
SWARMTR — Matter Network miner        https://github.com/goof313/SWARMTR

Just run it. The first time, it asks for your MATTER address and saves config.json.

Tools:
  --selftest           check your GPUs against the reference trainer
  --emu-check          check the kernel on the CPU, no GPU needed
  --compile-check      compile the kernel for every supported GPU generation
  --bench              nanos per second on each GPU
  --mine [difficulty]  proof of training against a local target
  --list-devices       show detected GPUs
  --help, --version
";

fn seed(tag: &str) -> [u8; 32] {
    tagged("MATTER/VECTOR", &[tag.as_bytes()])
}

/// The dataset and seeds both the emulator and the GPU are checked against.
/// Small on purpose: a check should take seconds, not minutes.
fn check_case(n_rows: usize, n_nanos: u32) -> (Dataset, Vec<[u8; 32]>, HParams) {
    let cutoff = 1_767_225_600u64;
    let (train_set, _) = synth::dataset(seed("demo"), n_rows, cutoff).back_dated_split(cutoff);
    let seeds: Vec<[u8; 32]> = (0..n_nanos).map(|k| tagged("MATTER/SWARM", &[&k.to_be_bytes()])).collect();
    (train_set, seeds, hparams(HP_DEFAULT).unwrap())
}

/// What the reference says the weights hashes must be.
fn reference_hashes(data: &Dataset, seeds: &[[u8; 32]]) -> Vec<String> {
    seeds
        .iter()
        .map(|s| {
            let spec = matter_core::types::NanoSpec {
                task_id: seed("task"),
                seed: *s,
                arch_id: matter_train::ARCH_FP1024_H16,
                hparam_id: HP_DEFAULT,
                data_hash: data.hash(),
                code_version: 1,
            };
            let w = matter_train::train(data, &spec, matter_train::ARCH_FP1024_H16, HP_DEFAULT).expect("reference");
            hex(&w.hash())
        })
        .collect()
}

/// Compile the kernel for the CPU and run it against the reference. This needs
/// no GPU, so it runs in CI on every change: if the kernel and the reference
/// ever disagree, the build fails instead of the chain splitting.
fn emu_check(threads: &[u32]) {
    let (data, seeds, hp) = check_case(400, 3);
    let dir = std::env::temp_dir().join(format!("swarmtr-emu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let job_path = dir.join("job.bin");
    std::fs::write(&job_path, job::encode(&data, &seeds, &hp)).expect("write job");

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let exe = dir.join("emu");
    let cc = std::env::var("CXX").unwrap_or_else(|_| "g++".into());
    let out = std::process::Command::new(&cc)
        .args(["-std=c++20", "-O2", "-pthread"])
        .arg(root.join("emu/emu.cpp"))
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap_or_else(|e| panic!("cannot run {cc}: {e}"));
    if !out.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&out.stderr));
        std::process::exit(1);
    }

    println!("Reference: training {} nanos on {} rows…", seeds.len(), data.rows.len());
    let t = Instant::now();
    let want = reference_hashes(&data, &seeds);
    println!("  {:.1?}\n", t.elapsed());

    let mut failed = false;
    for &n in threads {
        let t = Instant::now();
        let r = std::process::Command::new(&exe).arg(&job_path).arg(n.to_string()).output().expect("run emu");
        let got: Vec<String> = String::from_utf8_lossy(&r.stdout).lines().map(|l| l.trim().to_string()).collect();
        if got == want {
            println!("kernel on {n:>2} thread(s): matches the reference ({:.1?})", t.elapsed());
        } else {
            failed = true;
            println!("kernel on {n:>2} thread(s): MISMATCH");
            for (i, (a, b)) in want.iter().zip(got.iter().chain(core::iter::repeat(&String::new()))).enumerate() {
                if a != b {
                    println!("  nano {i}: reference {a}\n          kernel    {b}");
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    if failed {
        eprintln!("\nThe kernel does not agree with the reference. It must not mine.");
        std::process::exit(1);
    }
    println!("\nEMULATOR CHECK PASSED — the kernel computes consensus exactly.");
}

fn compile_check() {
    let src = kernel::cuda_source();
    let archs = [(6, 1), (7, 0), (7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (12, 0)];
    let mut ok = true;
    for cc in archs {
        let t = Instant::now();
        match gpu::compile_cubin(&src, cc) {
            Ok(b) => println!("sm_{}{}: OK  ({} KB, {:.1?})", cc.0, cc.1, b.len() / 1024, t.elapsed()),
            Err(e) => {
                ok = false;
                println!("sm_{}{}: FAILED\n{e}", cc.0, cc.1);
            }
        }
    }
    if !ok {
        std::process::exit(1);
    }
}

mod gpu;

use gpu::Gpu;

fn list_devices() {
    let n = match gpu::device_count() {
        Ok(n) => n,
        Err(e) => return eprintln!("\nERROR: {e}"),
    };
    if n == 0 {
        return eprintln!("no NVIDIA GPUs found");
    }
    for i in 0..n {
        match Gpu::open(i) {
            Ok(g) => println!(
                "GPU{i}: {}  sm_{}{}  {:.1} GB  {} SMs  bus {:02x}",
                g.name,
                g.cc.0,
                g.cc.1,
                g.total_mem as f64 / 1e9,
                g.sms,
                g.pci_bus
            ),
            Err(e) => println!("GPU{i}: cannot open ({e})"),
        }
    }
}

fn devices_or_exit() -> Vec<usize> {
    match gpu::device_count() {
        Ok(0) => {
            eprintln!("\nERROR: no NVIDIA GPUs found");
            std::process::exit(1);
        }
        Ok(n) => (0..n).collect(),
        Err(e) => {
            eprintln!("\nERROR: {e}");
            std::process::exit(1);
        }
    }
}

/// Compare each GPU against the reference trainer. A card that disagrees must
/// never mine: its blocks would be rejected and its findings struck.
fn selftest() {
    let (data, seeds, hp) = check_case(400, 4);
    println!("Reference: training {} nanos on {} rows on the CPU…", seeds.len(), data.rows.len());
    let t = Instant::now();
    let want = reference_hashes(&data, &seeds);
    println!("  {:.1?}\n", t.elapsed());

    let mut failed = false;
    for d in devices_or_exit() {
        let mut g = match Gpu::open(d) {
            Ok(g) => g,
            Err(e) => {
                failed = true;
                println!("GPU{d}: cannot open ({e})");
                continue;
            }
        };
        print!("GPU{d} {}: ", g.name);
        match g.train_batch(&data, &seeds, &hp) {
            Ok(h) => {
                let got: Vec<String> = h.iter().map(|x| hex(x)).collect();
                if got == want {
                    println!("PASS (kernel compiled in {:.1}s)", g.last_compile_secs);
                } else {
                    failed = true;
                    println!("FAIL");
                    for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                        if a != b {
                            println!("  nano {i}: reference {a}\n          this GPU  {b}");
                        }
                    }
                }
            }
            Err(e) => {
                failed = true;
                println!("FAIL — {e}");
            }
        }
    }
    if failed {
        eprintln!("\nA GPU does not agree with the reference. Do not mine on it.");
        std::process::exit(1);
    }
    println!("\nAll good: your GPUs train nanos exactly like the reference.");
}

fn bench() {
    let (data, _, hp) = check_case(2_000, 1);
    println!("Training nanos on {} rows (the real epoch size)\n", data.rows.len());
    let mut total = 0.0;
    for d in devices_or_exit() {
        let mut g = match Gpu::open(d) {
            Ok(g) => g,
            Err(e) => {
                println!("GPU{d}: cannot open ({e})");
                continue;
            }
        };
        let batch = g.max_batch(data.rows.len()).min(g.sms.max(1) * 8);
        let seeds: Vec<[u8; 32]> = (0..batch).map(|k| tagged("MATTER/BENCH", &[&k.to_be_bytes()])).collect();
        // One warm-up batch pays the compile and the first allocations.
        if let Err(e) = g.train_batch(&data, &seeds[..1], &hp) {
            println!("GPU{d}: {e}");
            continue;
        }
        let t = Instant::now();
        match g.train_batch(&data, &seeds, &hp) {
            Ok(_) => {
                let rate = batch as f64 / t.elapsed().as_secs_f64();
                total += rate;
                println!("GPU{d} {:<24} {rate:>8.1} nanos/s   (batch {batch}, {:.1?})", g.name, t.elapsed());
            }
            Err(e) => println!("GPU{d}: {e}"),
        }
    }
    if total > 0.0 {
        println!("\ntotal {total:.1} nanos/s — this is the hashrate, and every one of them is a trained model");
    }
}

/// Proof of Training against a local target, so a rig can be checked end to end
/// before the network exists.
fn mine(difficulty: u64) {
    use matter_core::block::{meets_target, pot_seed, target_from_difficulty};
    let (data, _, hp) = check_case(1_000, 1);
    let target = target_from_difficulty(difficulty);
    let miner = matter_core::keys::SecretKey::from_seed(seed("alice")).address();
    let prev = seed("prev-block");
    let task_id = seed("task");
    println!("Proof of Training at difficulty {difficulty}");
    println!("target {}\n", hex(&target));

    let d = devices_or_exit()[0];
    let mut g = Gpu::open(d).unwrap_or_else(|e| {
        eprintln!("\nERROR: {e}");
        std::process::exit(1)
    });
    let batch = g.max_batch(data.rows.len()).min(g.sms.max(1) * 8);
    let t = Instant::now();
    let mut tried = 0u64;
    for round in 0u64.. {
        let seeds: Vec<[u8; 32]> =
            (0..batch as u64).map(|i| pot_seed(&prev, &miner, round * batch as u64 + i, &task_id)).collect();
        let hashes = match g.train_batch(&data, &seeds, &hp) {
            Ok(h) => h,
            Err(e) => return eprintln!("GPU{d}: {e}"),
        };
        for (i, h) in hashes.iter().enumerate() {
            tried += 1;
            if meets_target(h, &target) {
                println!("block found after {tried} trainings in {:.1?}", t.elapsed());
                println!("  nonce        {}", round * batch as u64 + i as u64);
                println!("  weights hash {}", hex(h));
                println!("  {:.0} trainings/s", tried as f64 / t.elapsed().as_secs_f64());
                return;
            }
        }
        if tried > 200_000 {
            println!("gave up after {tried} trainings — lower the difficulty");
            return;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |f: &str| args.iter().any(|a| a == f);
    if has("--help") || has("-h") {
        return print!("{HELP}");
    }
    if has("--version") {
        return println!("SWARMTR {}", env!("CARGO_PKG_VERSION"));
    }
    if has("--emu-check") {
        return emu_check(&[1, 4, 16]);
    }
    if has("--compile-check") {
        return compile_check();
    }
    println!("SWARMTR {} — Matter Network miner, Proof of Training", env!("CARGO_PKG_VERSION"));
    if has("--list-devices") {
        return list_devices();
    }
    if has("--selftest") {
        return selftest();
    }
    if has("--bench") {
        return bench();
    }
    if has("--mine") {
        let d = args.iter().position(|a| a == "--mine").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok());
        return mine(d.unwrap_or(1024));
    }
    println!();
    println!("The Matter network is not live yet, so there is nothing to mine against.");
    println!("What works today, and what you should run on a new rig:");
    println!("  swarmtr --selftest     your GPUs against the reference trainer");
    println!("  swarmtr --bench        nanos per second");
    println!("  swarmtr --mine 1024    proof of training against a local target");
}
