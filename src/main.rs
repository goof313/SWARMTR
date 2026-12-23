//! SWARMTR — the Matter Network miner.
//!
//! Mining is training: the GPU trains nanos, and a nano whose trained weights
//! hash below the target is a block. Everything the GPU produces must match the
//! CPU reference in goof313/matter-network bit for bit, so SWARMTR checks itself
//! against that reference before it will mine.

mod config;
mod devfee;
mod job;
mod kernel;
mod net;

use std::time::Instant;

use matter_core::hash::{hex, tagged};
use matter_train::synth;
use matter_train::{hparams, Dataset, HParams, HP_DEFAULT};

const HELP: &str = "\
SWARMTR — Matter Network miner        https://github.com/goof313/SWARMTR

Just run it. The first time, it asks for your MATTER address and saves config.json.
Then it mines against the node in config.json.

SWARMTR takes a 2.5% dev fee: one round in forty is mined to the development
address. Nothing is deducted from what you are paid and nothing is sent after
the fact — a fee round simply mines to that address, and the chain pays it
directly. See src/devfee.rs, which is the whole of it.

Tools:
  --node URL           mine against this node instead of the one in config.json
  --address ADDR       mine to this address instead of the one in config.json
  --selftest           check your GPUs against the reference trainer, on both schedules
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
fn check_case(n_rows: usize, n_nanos: u32, hparam_id: u16) -> (Dataset, Vec<[u8; 32]>, HParams) {
    let cutoff = 1_767_225_600u64;
    let (train_set, _) = synth::dataset(seed("demo"), n_rows, cutoff).back_dated_split(cutoff);
    let seeds: Vec<[u8; 32]> = (0..n_nanos).map(|k| tagged("MATTER/SWARM", &[&k.to_be_bytes()])).collect();
    (train_set, seeds, hparams(hparam_id).unwrap())
}

/// What the reference says the weights hashes must be.
fn reference_hashes(data: &Dataset, seeds: &[[u8; 32]], hparam_id: u16) -> Vec<String> {
    reference_hashes_with(data, seeds, hparam_id, hparams(hparam_id).expect("known schedule"))
}

/// The reference's own account of its stages, for comparing a card against.
///
/// `None` for the fixed-length schedule, which has no validation pass and so no
/// stages to compare: there, a disagreement is in the training loop itself.
fn ref_trace(data: &Dataset, seed_bytes: &[u8; 32], hparam_id: u16) -> Option<matter_train::Trace> {
    let hp = hparams(hparam_id)?;
    if hp.val_shift == 0 {
        return None;
    }
    let spec = matter_core::types::NanoSpec {
        task_id: seed("task"),
        seed: *seed_bytes,
        arch_id: matter_train::ARCH_FP1024_H16,
        hparam_id,
        data_hash: data.hash(),
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };
    let a = matter_train::arch(matter_train::ARCH_FP1024_H16)?;
    matter_train::train_traced(data, &spec, a, hp).ok().map(|(_, t)| t)
}

/// The same, for a schedule with a step count the table does not name. The
/// emulator is slow — sixteen threads through two barriers per shuffle — so the
/// equivalence check runs short versions of the real schedules.
fn reference_hashes_with(data: &Dataset, seeds: &[[u8; 32]], hparam_id: u16, hp: HParams) -> Vec<String> {
    seeds
        .iter()
        .map(|s| {
            let spec = matter_core::types::NanoSpec {
                task_id: seed("task"),
                seed: *s,
                arch_id: matter_train::ARCH_FP1024_H16,
                hparam_id,
                data_hash: data.hash(),
                code_version: matter_core::types::TRAINER_CODE_VERSION,
            };
            // The schedule being checked, not a hardcoded one. Passing
            // HP_DEFAULT here regardless meant the reference trained the
            // fixed-length schedule while the GPU trained whatever was asked
            // for, and reported working cards as disagreeing with it.
            let w = matter_train::train_explicit(data, &spec, matter_train::arch(matter_train::ARCH_FP1024_H16).expect("known arch"), hp)
                .expect("reference");
            hex(&w.hash())
        })
        .collect()
}

/// Where the emulator's source is, if it can be found.
///
/// Beside the executable first, which is where a release package puts it, then
/// the tree this was built from. The build path alone is what shipped until now,
/// and it is meaningless on anyone else's machine: a released binary looked for
/// `/home/runner/work/SWARMTR/SWARMTR/emu/emu.cpp` and failed with a compiler
/// error about a directory the user had never heard of. The README sends people
/// without an NVIDIA card to this command, so it has to work from a package.
fn emu_root() -> Option<std::path::PathBuf> {
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(Some(d)) = std::env::current_exe().map(|e| e.parent().map(|d| d.to_path_buf())) {
        roots.push(d);
    }
    roots.push(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    roots.into_iter().find(|r| r.join("emu/emu.cpp").is_file())
}

/// Compile the kernel for the CPU and run it against the reference. This needs
/// no GPU, so it runs in CI on every change: if the kernel and the reference
/// ever disagree, the build fails instead of the chain splitting.
fn emu_check() {
    let dir = std::env::temp_dir().join(format!("swarmtr-emu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");

    let Some(root) = emu_root() else {
        eprintln!("--emu-check needs the emulator's source, and it is not here.");
        eprintln!();
        eprintln!("Looked beside the executable and in the build tree. A release package");
        eprintln!("carries emu/ and kernel/ next to the binary; if those are missing, run");
        eprintln!("this from a source checkout instead:");
        eprintln!("    git clone https://github.com/goof313/SWARMTR && cd SWARMTR");
        eprintln!("    cargo run --release -- --emu-check");
        std::process::exit(2);
    };
    let exe = dir.join("emu");
    let cc = std::env::var("CXX").unwrap_or_else(|_| "g++".into());
    let out = match std::process::Command::new(&cc)
        .args(["-std=c++20", "-O2", "-pthread"])
        .arg(root.join("emu/emu.cpp"))
        .arg("-o")
        .arg(&exe)
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            // The README sends people without a GPU here, so this has to say what
            // to install rather than name a binary that is missing.
            eprintln!("--emu-check compiles the kernel for the CPU and needs a C++ compiler.");
            eprintln!("Could not run {cc}: {e}");
            eprintln!();
            eprintln!("Install one, or point CXX at it:");
            eprintln!("    Debian/Ubuntu   sudo apt install g++");
            eprintln!("    Fedora          sudo dnf install gcc-c++");
            eprintln!("    macOS           xcode-select --install   (then CXX=clang++)");
            std::process::exit(2);
        }
    };
    if !out.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&out.stderr));
        std::process::exit(1);
    }

    // Both schedules, and more than one length each.
    //
    // The fixed-length loop alone is not what a miner would run: a nano trained
    // that way memorises its rows and transfers nothing, so the schedule worth
    // checking is the validated one — a seed-drawn split, held-out pairs scored
    // as training goes, and a second pass retrained for whatever length
    // validated best. A kernel can agree on the first and disagree on the
    // second, and the lengths matter because a disagreement that only shows up
    // after a reshuffle or a decay step would otherwise pass unnoticed.
    let real = hparams(matter_train::HP_EARLY_STOP).expect("the validated schedule exists");
    let plain = hparams(HP_DEFAULT).expect("the fixed-length schedule exists");
    //
    // The last case is the one a miner actually runs: the consensus schedule
    // untouched, so its length comes from `resolved_steps` rather than from a
    // number written here. The four short cases all pin an explicit step count
    // below the ceiling, which means the clamp never binds in them — they prove
    // the loops agree but say nothing about the arithmetic that decides how long
    // to run. On 400 rows the ceiling resolves to the floor of 24,000, which is
    // mining as it will happen, and it is the case most worth being sure of.
    let cases: [(&str, HParams); 5] = [
        ("fixed-length, 2k steps", HParams { steps: 2_000, ..plain }),
        ("fixed-length, 6k steps", HParams { steps: 6_000, ..plain }),
        ("validated, 2k steps", HParams { steps: 2_000, eval_every: 250, ..real }),
        ("validated, 6k steps", HParams { steps: 6_000, eval_every: 250, ..real }),
        ("validated, consensus ceiling", real),
    ];

    let mut failed = false;
    for (label, hp) in cases {
        let (data, seeds, _) = check_case(400, 3, HP_DEFAULT);
        let id = if hp.val_shift > 0 { matter_train::HP_EARLY_STOP } else { HP_DEFAULT };
        let job_path = dir.join("job.bin");
        std::fs::write(&job_path, job::encode(&data, &seeds, &hp)).expect("write job");

        let want = reference_hashes_with(&data, &seeds, id, hp);
        let t = Instant::now();
        let r = std::process::Command::new(&exe).arg(&job_path).output().expect("run emu");
        let got: Vec<String> = String::from_utf8_lossy(&r.stdout).lines().map(|l| l.trim().to_string()).collect();
        if got == want {
            println!("{label}: matches the reference ({:.1?})", t.elapsed());
        } else {
            failed = true;
            println!("{label}: MISMATCH");
            for (i, (a, b)) in want.iter().zip(got.iter().chain(core::iter::repeat(&String::new()))).enumerate() {
                if a != b {
                    println!("  nano {i}: reference {a}\n          kernel    {b}");
                }
            }
        }
    }

    std::fs::remove_dir_all(&dir).ok();
    if failed {
        eprintln!("\nThe kernel does not agree with the reference trainer.");
        std::process::exit(1);
    }
    println!("\nThe kernel agrees with the reference on both schedules.");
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
    // Both schedules, because a card has to reproduce whichever one the network
    // asks for. The validated one is the harder test by far: it holds rows back
    // from the seed, scores held-out pairs as it goes, picks its own stopping
    // point and then retrains from scratch for that long. A card that agrees on
    // the fixed-length schedule can still disagree on that one, and a
    // disagreement is not a slight inaccuracy — the weights hash is a consensus
    // value, so every block such a card finds is rejected.
    let cases: [(&str, u16); 2] =
        [("fixed-length", HP_DEFAULT), ("validated early stopping", matter_train::HP_EARLY_STOP)];

    let mut failed = false;
    for (label, id) in cases {
        let (data, seeds, hp) = check_case(400, 4, id);
        println!("Reference ({label}): training {} nanos on {} rows on the CPU…", seeds.len(), data.rows.len());
        let t = Instant::now();
        let want = reference_hashes(&data, &seeds, id);
        println!("  {:.1?}\n", t.elapsed());

        for d in devices_or_exit() {
            let mut g = match Gpu::open(d) {
                Ok(g) => g,
                Err(e) => {
                    failed = true;
                    println!("GPU{d}: cannot open ({e})");
                    continue;
                }
            };
            print!("GPU{d} {} [{label}]: ", g.name);
            match g.train_batch(&data, &seeds, &hp) {
                Ok(h) => {
                    let got: Vec<String> = h.iter().map(|x| hex(x)).collect();
                    if got == want {
                        println!("PASS (kernel compiled in {:.1}s)", g.last_compile_secs);
                    } else {
                        failed = true;
                        println!("FAIL");
                        let traces = g.traces();
                        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                            if a != b {
                                println!("  nano {i}: reference {a}\n          this GPU  {b}");
                                // Where the two parted company, rather than only
                                // that they did. A hash tells you nothing about
                                // which of twenty-four thousand steps went wrong,
                                // and that ambiguity once sent me looking for a
                                // CUDA bug in a kernel that did not have one —
                                // the step count was being resolved two
                                // different ways on the host.
                                if let (Some(gt), Some(rt)) = (traces.get(i), ref_trace(&data, &seeds[i], id).as_ref()) {
                                    let diff = |name: &str, r: u32, k: u32| {
                                        if r != k {
                                            println!("          {name}: reference {r}, this GPU {k}  <= first difference");
                                            true
                                        } else {
                                            false
                                        }
                                    };
                                    let found = diff("held-out rows", rt.n_val, gt.n_val)
                                        || diff("scored pairs", rt.n_pairs, gt.n_pairs)
                                        || {
                                            let r: Vec<(u32, i32)> =
                                                rt.evals.iter().map(|&(st, sc)| (st, sc as i32)).collect();
                                            match r.iter().zip(&gt.evals).position(|(x, y)| x != y) {
                                                Some(k) => {
                                                    println!(
                                                        "          evaluation {}: reference step {} score {}, this GPU step {} score {}  <= first difference",
                                                        k + 1, r[k].0, r[k].1, gt.evals[k].0, gt.evals[k].1
                                                    );
                                                    true
                                                }
                                                None if r.len() != gt.evals.len() => {
                                                    println!(
                                                        "          evaluations: reference made {}, this GPU made {}  <= first difference",
                                                        r.len(), gt.evals.len()
                                                    );
                                                    true
                                                }
                                                None => false,
                                            }
                                        }
                                        || diff("chosen length", rt.best_steps, gt.best_steps);
                                    if !found {
                                        println!("          every stage agrees, so the divergence is inside pass two");
                                    }
                                }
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
        println!();
    }
    if failed {
        eprintln!("A GPU does not agree with the reference. Do not mine on it.");
        std::process::exit(1);
    }
    println!("All good: your GPUs train nanos exactly like the reference, on both schedules.");
}

fn bench() {
    let (data, _, hp) = check_case(2_000, 1, HP_DEFAULT);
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
    let (data, _, hp) = check_case(1_000, 1, HP_DEFAULT);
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
        return emu_check();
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
    // No tool flag: mine for real against a node.
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let path = config::Config::path();
    let cfg = match config::Config::load(&path) {
        Some(c) => c,
        None => match config::Config::prompt() {
            Some(c) => {
                match c.save(&path) {
                    Ok(()) => println!("\nSaved {}", path.display()),
                    Err(e) => println!("\nCould not save {}: {e}", path.display()),
                }
                c
            }
            None => {
                println!("\nNothing to mine to. Run again when you have an address.");
                return;
            }
        },
    };
    let address = match flag("--address") {
        Some(a) => match matter_core::keys::Address::parse(&a) {
            Ok(a) => a,
            Err(_) => return eprintln!("\nERROR: {a} is not a MATTER address"),
        },
        None => cfg.address,
    };
    let node = flag("--node").map(|n| n.trim_end_matches('/').to_string()).unwrap_or(cfg.node);
    mine_network(&node, address);
}


/// Mine against a live node: ask for work, train until something beats the
/// target, hand back the nonce.
fn mine_network(node: &str, operator: matter_core::keys::Address) {
    use matter_core::block::{meets_target, pot_seed};

    let dev = devfee::dev_address();
    println!();
    println!("Mining to  {operator}");
    println!("Node       {node}");
    println!("Dev fee    {:.1}% — one round in {} mines to {}", devfee::FEE_PERCENT, devfee::FEE_EVERY, dev);
    println!();

    let d = devices_or_exit()[0];
    let mut g = match Gpu::open(d) {
        Ok(g) => g,
        Err(e) => return eprintln!("ERROR: {e}"),
    };

    let idle = synth::idle();
    let hp = hparams(HP_DEFAULT).expect("default hyperparameters");
    let mut round = 0u64;
    let mut parent = [0u8; 32];
    let mut nonce_base = 0u64;
    let mut trained = 0u64;
    let t0 = Instant::now();

    loop {
        let work = match net::get_work(node) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("{e}");
                std::thread::sleep(std::time::Duration::from_secs(5));
                continue;
            }
        };

        // Training is deterministic, so the same parent and nonce always give
        // the same nano. The nonce may only restart when the parent changes;
        // otherwise a rig repeats work it has already done, for ever.
        if work.prev != parent {
            parent = work.prev;
            nonce_base = 0;
        }

        // Only the idle dataset can be generated locally. A real task publishes
        // its data, and until that is downloaded there is nothing to train on
        // that anyone would accept.
        if work.data_hash != idle.hash() {
            match &work.dataset_url {
                Some(u) => println!("This task needs its dataset from {u} — not supported yet, waiting."),
                None => println!("This task's dataset is not available from this node, waiting."),
            }
            std::thread::sleep(std::time::Duration::from_secs(15));
            continue;
        }

        let (miner, is_fee) = devfee::miner_for_round(round, &operator, &dev);
        let batch = g.max_batch(idle.rows.len()).min(g.sms.max(1) * 8).max(1);
        let seeds: Vec<[u8; 32]> = (0..batch as u64)
            .map(|i| pot_seed(&work.prev, &miner, nonce_base + i, &work.task_id))
            .collect();

        let hashes = match g.train_batch(&idle, &seeds, &hp) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("GPU{d}: {e}");
                return;
            }
        };
        trained += hashes.len() as u64;

        for (i, h) in hashes.iter().enumerate() {
            if !meets_target(h, &work.target) {
                continue;
            }
            let nonce = nonce_base + i as u64;
            match net::submit(node, nonce, &miner.to_text(), &work.prev) {
                Ok(Ok(height)) => {
                    let whose = if is_fee { "  [dev fee round]" } else { "" };
                    println!("Block {height} accepted after {trained} trainings{whose}");
                }
                // Losing a race is the common case, not a fault.
                Ok(Err(why)) => println!("Block at height {} not accepted: {why}", work.height),
                Err(e) => eprintln!("{e}"),
            }
            break;
        }

        nonce_base += batch as u64;
        round += 1;
        if round.is_multiple_of(20) {
            println!("{:.0} nanos/s, {trained} trained", trained as f64 / t0.elapsed().as_secs_f64());
        }
    }
}

#[cfg(test)]
mod selftest_checks {
    use super::*;

    /// The reference must train the schedule it is asked about.
    ///
    /// It used to pass HP_DEFAULT to the trainer whatever it was handed, so
    /// checking the validated schedule compared a GPU running that schedule
    /// against a reference running the fixed-length one. Five working cards were
    /// told not to mine, and it looked exactly like a kernel bug: every GPU
    /// agreed with every other and disagreed with the reference.
    ///
    /// matter-train now refuses a spec that contradicts its arguments, so the
    /// old mistake would panic rather than mislead. This checks the behaviour
    /// directly as well, because the next such slip might not contradict
    /// anything.
    #[test]
    fn the_reference_honours_the_schedule_it_is_given() {
        let (data, seeds, _) = check_case(200, 2, HP_DEFAULT);
        let fixed = reference_hashes(&data, &seeds, HP_DEFAULT);
        let validated = reference_hashes(&data, &seeds, matter_train::HP_EARLY_STOP);
        assert_eq!(fixed.len(), 2);
        assert_ne!(
            fixed, validated,
            "the two schedules must train different models, or the self-test proves nothing"
        );
    }

    /// And both schedules must be ones the trainer actually implements, or the
    /// self-test would pass by never running.
    #[test]
    fn both_checked_schedules_exist() {
        assert!(hparams(HP_DEFAULT).is_some());
        let validated = hparams(matter_train::HP_EARLY_STOP).expect("the validated schedule exists");
        assert!(validated.val_shift > 0, "it must hold rows back");
        assert!(validated.eval_every > 0, "and actually evaluate");
    }
}

#[cfg(test)]
mod launch_agreement {
    use super::*;

    /// Every path that feeds the kernel must resolve the same step count.
    ///
    /// This is the test that was missing. The ceiling moved from a fixed count
    /// to one scaled by the dataset; `job::encode` was taught to resolve it and
    /// the GPU launch was not, so the cards were handed 256,000 steps while
    /// every node verified against 24,000. Six working GPUs failed a check that
    /// had just passed on CPU, because `--emu-check` reads the job file and so
    /// exercised only the path that had been fixed.
    ///
    /// Reading the step count back out of the encoded job is the point: it
    /// compares what the kernel is actually told, not what two call sites happen
    /// to say in source.
    #[test]
    fn the_job_and_the_gpu_launch_agree_on_the_step_count() {
        for rows in [292usize, 400, 1_024, 47_191] {
            let data = synth::dataset(seed("agree"), rows, 0);
            for id in [HP_DEFAULT, matter_train::HP_EARLY_STOP] {
                let hp = hparams(id).expect("known schedule");
                // What the job file carries, read back from its bytes.
                let bytes = job::encode(&data, &[[0u8; 32]], &hp);
                let in_job = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
                // What the GPU launch passes.
                let at_launch = matter_train::resolved_steps(&hp, data.rows.len());
                assert_eq!(
                    in_job, at_launch,
                    "schedule {id} on {} rows: job says {in_job}, launch says {at_launch}",
                    data.rows.len()
                );
                // And both must be what the reference trains for.
                if hp.val_shift == 0 {
                    assert_eq!(in_job, hp.steps, "the fixed-length schedule trains its full length");
                } else {
                    assert_eq!(in_job, matter_train::ceiling_for(data.rows.len()).min(hp.steps));
                }
            }
        }
    }
}

#[cfg(test)]
mod trace_checks {
    use super::*;

    /// The stages the failure report compares against must themselves be right.
    ///
    /// A diagnostic that reports confidently from a wrong reference is worse
    /// than none, so these are pinned to values the CPU emulator reported
    /// independently for the same configuration: 73 rows held out of 292, 2,048
    /// scored pairs, six evaluations, and 16,000 steps chosen for nano 0.
    #[test]
    fn the_reference_trace_matches_what_the_emulator_reported() {
        let (data, seeds, _) = check_case(400, 4, matter_train::HP_EARLY_STOP);
        let t = ref_trace(&data, &seeds[0], matter_train::HP_EARLY_STOP).expect("the validated schedule traces");
        assert_eq!(data.rows.len(), 292);
        assert_eq!(t.n_val, 73, "a quarter of the rows are held out of pass one");
        assert_eq!(t.n_pairs, 2_048);
        assert_eq!(t.evals.len(), 6, "a 24,000 step ceiling evaluated every 4,000");
        assert_eq!(t.best_steps, 16_000);
        assert_eq!(t.evals[0].0, 4_000, "the first evaluation is one interval in");
        assert_eq!(t.evals[5].0, 24_000, "the last lands exactly on the ceiling");
        // The chosen length must be one it actually evaluated, or the report
        // would be comparing against a step count nothing was measured at.
        assert!(t.evals.iter().any(|&(step, _)| step == t.best_steps));
        // And it must be the best-scoring one.
        let best = t.evals.iter().max_by_key(|&&(_, score)| score).unwrap();
        assert_eq!(best.0, t.best_steps, "the chosen length is the best scoring one");
    }

    /// The fixed-length schedule has no stages, and must say so rather than
    /// inventing some: a disagreement there is in the training loop itself.
    #[test]
    fn the_fixed_length_schedule_has_no_stages_to_compare() {
        let (data, seeds, _) = check_case(400, 1, HP_DEFAULT);
        assert!(ref_trace(&data, &seeds[0], HP_DEFAULT).is_none());
    }
}
