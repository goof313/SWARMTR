//! The flat job format the kernel reads.
//!
//! Rows are stored as offsets into one bit array so a GPU block can walk the
//! dataset without pointer chasing, and so the emulator and the GPU read exactly
//! the same bytes.

use matter_train::{Dataset, HParams};

/// `u32 n_rows, n_bits_total, n_nanos, steps, lr_shift; i32 init_range;`
/// then `row_off[n_rows+1]`, `bits[n_bits_total]`, `value[n_rows]`,
/// `seeds[32 * n_nanos]`. All little-endian, which is what both targets are.
pub fn encode(data: &Dataset, seeds: &[[u8; 32]], hp: &HParams) -> Vec<u8> {
    let total_bits: usize = data.rows.iter().map(|r| r.bits.len()).sum();
    let mut b = Vec::with_capacity(64 + (total_bits + data.rows.len() * 2) * 4 + seeds.len() * 32);
    let u32s = |v: u32, b: &mut Vec<u8>| b.extend_from_slice(&v.to_le_bytes());
    u32s(data.rows.len() as u32, &mut b);
    u32s(total_bits as u32, &mut b);
    u32s(seeds.len() as u32, &mut b);
    // The resolved ceiling, not the schedule's cap. matter_train::resolved_steps is
    // the single definition the reference trainer uses too: a step count the GPU
    // and the reference disagreed on would make every card look broken, which is
    // exactly what a duplicated consensus value did here once already.
    u32s(matter_train::resolved_steps(hp, data.rows.len()), &mut b);
    u32s(hp.lr_shift, &mut b);
    b.extend_from_slice(&hp.init_range.to_le_bytes());
    // The validated schedule's parameters. Without these the emulator could
    // only ever check the fixed-length loop, which is not the one worth mining.
    u32s(hp.val_shift, &mut b);
    u32s(hp.eval_every, &mut b);
    u32s(hp.decay_shift, &mut b);
    u32s(hp.decay_every, &mut b);

    let mut off = 0u32;
    b.extend_from_slice(&off.to_le_bytes());
    for r in &data.rows {
        off += r.bits.len() as u32;
        b.extend_from_slice(&off.to_le_bytes());
    }
    for r in &data.rows {
        for x in &r.bits {
            b.extend_from_slice(&x.to_le_bytes());
        }
    }
    for r in &data.rows {
        b.extend_from_slice(&r.value.to_le_bytes());
    }
    for s in seeds {
        b.extend_from_slice(s);
    }
    b
}

/// The three flat arrays a GPU launch needs, in the same order as `encode`.
pub fn arrays(data: &Dataset) -> (Vec<u32>, Vec<u32>, Vec<i32>) {
    let mut row_off = Vec::with_capacity(data.rows.len() + 1);
    let mut bits = Vec::new();
    let mut value = Vec::with_capacity(data.rows.len());
    let mut off = 0u32;
    row_off.push(0);
    for r in &data.rows {
        off += r.bits.len() as u32;
        row_off.push(off);
        bits.extend_from_slice(&r.bits);
        value.push(r.value);
    }
    (row_off, bits, value)
}
