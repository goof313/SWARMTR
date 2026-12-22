//! The kernel must agree with the reference trainer, bit for bit.
//!
//! nano_core.h is what the GPU runs, and it has to reproduce
//! crates/matter-train exactly: a nano's weights hash is a consensus value, so a
//! kernel that rounds one gradient differently does not run slightly wrong, it
//! mines blocks that every node rejects.
//!
//! Until now the only way to check that was to run it on a card. These tests
//! compile the same headers for the CPU — sixteen threads and a real barrier in
//! place of a warp — and compare against the Rust trainer here.

use std::path::{Path, PathBuf};
use std::process::Command;

use matter_core::hash::{hex, tagged};
use matter_core::types::NanoSpec;
use matter_train::{hparams, synth, train_explicit, Dataset, HParams, ARCH_FP1024_H16, HP_DEFAULT};

/// Build the emulator. Returns None when there is no C compiler, so the suite
/// still runs on a machine without one rather than failing for the wrong reason.
fn build_emulator(dir: &Path) -> Option<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernel");
    let main = dir.join("main.cpp");
    std::fs::write(
        &main,
        format!(
            r#"
#include "{p}/prelude_cpu.h"
#include "{p}/shake.h"
#include "{p}/nano_core.h"
#include "{p}/entry_cpu.h"
#include <cstdio>
#ifdef SW_DEBUG_SCORES
void sw_dbg_score(unsigned step, int score, unsigned n_pairs) {{
    fprintf(stderr, "KERNEL step %u score %d pairs %u\n", step, score, n_pairs);
}}
#endif
#include <cstdlib>

int main(int argc, char** argv) {{
    // rows, bits-per-row, steps, lr_shift, init_range, then the seed as hex.
    u32 n_rows = (u32)atoi(argv[1]);
    u32 per = (u32)atoi(argv[2]);
    u32 steps = (u32)atoi(argv[3]);
    u32 lr_shift = (u32)atoi(argv[4]);
    int init_range = atoi(argv[5]);
    u32 val_shift = (u32)atoi(argv[6]);
    u32 eval_every = (u32)atoi(argv[7]);
    u32 decay_shift = (u32)atoi(argv[8]);
    u32 decay_every = (u32)atoi(argv[9]);
    u8 seed[32];
    for (int i = 0; i < 32; i++) {{
        unsigned v; sscanf(argv[10] + 2 * i, "%2x", &v); seed[i] = (u8)v;
    }}
    // The dataset arrives on stdin as raw little-endian words, so this harness
    // never has to agree with the reference about how to generate one.
    u32* row_off = (u32*)malloc((n_rows + 1) * 4);
    u32* bits = (u32*)malloc((u64)n_rows * per * 4);
    int* value = (int*)malloc((u64)n_rows * 4);
    if (fread(row_off, 4, n_rows + 1, stdin) != n_rows + 1) return 10;
    if (fread(bits, 4, (u64)n_rows * per, stdin) != (u64)n_rows * per) return 11;
    if (fread(value, 4, n_rows, stdin) != n_rows) return 12;

    u8 h[32];
    int tail[2 * SW_HIDDEN + 1];
    int rc = sw_emulate_nano(row_off, bits, value, n_rows, seed, steps, lr_shift, init_range, val_shift, eval_every,
                             decay_shift, decay_every, h, tail, 0);
    if (rc) return rc;
    for (int i = 0; i < 32; i++) printf("%02x", h[i]);
    printf("\n");
    return 0;
}}
"#,
            p = root.display()
        ),
    )
    .ok()?;

    let out = dir.join("emulate");
    let st = Command::new("c++")
        .args(["-O2", "-std=c++17", "-D_GNU_SOURCE", "-DSW_DEBUG_SCORES", "-pthread", "-o"])
        .arg(&out)
        .arg(&main)
        .output()
        .ok()?;
    if !st.status.success() {
        panic!("the kernel does not compile for the CPU:\n{}", String::from_utf8_lossy(&st.stderr));
    }
    Some(out)
}

/// Every row padded to the same length, so the harness can read a flat block.
fn fixed_width(data: &Dataset, per: usize) -> (Vec<u8>, Dataset) {
    let mut rows = data.rows.clone();
    for r in &mut rows {
        r.bits.truncate(per);
        while r.bits.len() < per {
            // Repeating the last bit keeps the row a valid set of indices while
            // leaving its length fixed.
            let last = *r.bits.last().unwrap_or(&0);
            r.bits.push(last);
        }
        r.bits.sort_unstable();
        r.bits.dedup();
        while r.bits.len() < per {
            let next = r.bits.last().map(|b| b + 1).unwrap_or(0) % 1024;
            if r.bits.contains(&next) {
                break;
            }
            r.bits.push(next);
        }
        r.bits.sort_unstable();
    }
    rows.retain(|r| r.bits.len() == per);

    let mut buf = Vec::new();
    let mut off = 0u32;
    buf.extend_from_slice(&off.to_le_bytes());
    for _ in &rows {
        off += per as u32;
        buf.extend_from_slice(&off.to_le_bytes());
    }
    for r in &rows {
        for b in &r.bits {
            buf.extend_from_slice(&b.to_le_bytes());
        }
    }
    for r in &rows {
        buf.extend_from_slice(&r.value.to_le_bytes());
    }
    (buf, Dataset { n_bits: data.n_bits, rows })
}

fn reference_hash(data: &Dataset, seed: [u8; 32], hp: HParams) -> String {
    let spec = NanoSpec {
        task_id: tagged("MATTER/TEST", &[b"kernel"]),
        seed,
        arch_id: ARCH_FP1024_H16,
        hparam_id: HP_DEFAULT,
        data_hash: data.hash(),
        code_version: matter_core::types::TRAINER_CODE_VERSION,
    };
    let w = train_explicit(data, &spec, matter_train::arch(ARCH_FP1024_H16).unwrap(), hp).expect("reference trains");
    hex(&w.hash())
}

fn run(exe: &Path, rows: u32, per: u32, hp: &HParams, seed: [u8; 32], payload: &[u8]) -> String {
    use std::io::Write;
    let mut c = Command::new(exe)
        .args([
            rows.to_string(),
            per.to_string(),
            hp.steps.to_string(),
            hp.lr_shift.to_string(),
            hp.init_range.to_string(),
            hp.val_shift.to_string(),
            hp.eval_every.to_string(),
            hp.decay_shift.to_string(),
            hp.decay_every.to_string(),
            hex(&seed),
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("emulator runs");
    c.stdin.as_mut().unwrap().write_all(payload).expect("feed the dataset");
    let o = c.wait_with_output().expect("emulator finishes");
    assert!(o.status.success(), "emulator failed: {:?}", o.status);
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

#[test]
fn the_kernel_reproduces_the_reference_trainer() {
    let dir = std::env::temp_dir().join(format!("swarmtr-kernel-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let Some(exe) = build_emulator(&dir) else {
        eprintln!("no C compiler here, so the kernel could not be checked");
        return;
    };

    let per = 48usize;
    let raw = synth::dataset(tagged("MATTER/TEST", &[b"kdata"]), 240, 0);
    let (payload, data) = fixed_width(&raw, per);
    assert!(data.rows.len() > 100, "enough rows to train on");

    // Short runs: a disagreement in rounding shows up almost immediately, and
    // sixteen threads through two barriers per shuffle are not quick.
    for steps in [0u32, 1, 2, 37, 500] {
        let hp = HParams { steps, ..hparams(HP_DEFAULT).unwrap() };
        let seed = tagged("MATTER/TEST", &[b"kseed", &steps.to_be_bytes()]);
        let want = reference_hash(&data, seed, hp);
        let got = run(&exe, data.rows.len() as u32, per as u32, &hp, seed, &payload);
        assert_eq!(got, want, "kernel and reference disagree after {steps} steps");
    }

    std::fs::remove_dir_all(&dir).ok();
}


/// The validated schedule, which is the one worth mining.
///
/// Early stopping is what makes a nano worth anything: trained to a fixed
/// length the model memorises its rows and transfers nothing. The kernel has to
/// reproduce the whole of it — the validation split drawn from the seed, the
/// pairs chosen from it, the concordance check every so often, and the second
/// pass retrained on every row for whatever length validated best — and agree
/// with the reference on the final weights hash, or a miner running it finds
/// blocks that no node will accept.
#[test]
fn the_kernel_reproduces_the_validated_schedule() {
    let dir = std::env::temp_dir().join(format!("swarmtr-sched-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let Some(exe) = build_emulator(&dir) else {
        eprintln!("no C++ compiler here, so the kernel could not be checked");
        return;
    };

    let per = 48usize;
    let raw = synth::dataset(tagged("MATTER/TEST", &[b"sdata"]), 300, 0);
    let (payload, data) = fixed_width(&raw, per);

    // The real schedule's shape, with a step ceiling the emulator can reach:
    // sixteen threads through two barriers per shuffle are not quick, and a
    // disagreement shows up in hundreds of steps as surely as in hundreds of
    // thousands.
    let real = hparams(matter_train::HP_EARLY_STOP).expect("the validated schedule exists");
    assert!(real.val_shift > 0, "it must actually hold rows back");
    for steps in [300u32, 700, 1_200] {
        // One evaluation, at the very end, so best_steps is forced to `steps`
        // on both sides and only the two-pass mechanics are under test.
        // The real schedule's own decay and a short evaluation interval, so
        // several evaluations happen and the stopping point is genuinely chosen
        // rather than forced.
        let hp = HParams { steps, eval_every: 100, ..real };
        let seed = tagged("MATTER/TEST", &[b"sseed", &steps.to_be_bytes()]);
        let want = reference_hash(&data, seed, hp);
        let got = run(&exe, data.rows.len() as u32, per as u32, &hp, seed, &payload);
        assert_eq!(got, want, "kernel and reference disagree on the validated schedule at {steps} steps");
    }

    // And the two schedules must not collapse into the same thing: if early
    // stopping made no difference the test above would pass for nothing.
    let seed = tagged("MATTER/TEST", &[b"distinct"]);
    let plain = HParams { steps: 1_200, ..hparams(HP_DEFAULT).unwrap() };
    let stopped = HParams { steps: 1_200, eval_every: 100, ..real };
    assert_ne!(
        reference_hash(&data, seed, plain),
        reference_hash(&data, seed, stopped),
        "the validated schedule should train a different model from the fixed-length one"
    );

    std::fs::remove_dir_all(&dir).ok();
}
