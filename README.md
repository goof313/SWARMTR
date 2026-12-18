# SWARMTR

The miner for [Matter Network](https://github.com/goof313/matter-network).

On Matter, **mining is training**. Your GPU trains small models — *nanos* —
against a disease target, and a nano whose trained weights hash below the
current target is a block. There is no hash puzzle: every GPU-second goes into
a model, and difficulty is the number of nano trainings the network performs per
block.

> **Status: Phase 2b.** The kernel is written and proven to match the reference
> trainer bit for bit. The Matter network is not live yet, so there is nothing
> to mine against — but `--selftest`, `--bench` and `--mine` work today and are
> what a new rig should be checked with.

## Install: 3 steps

**Windows**
1. Download `swarmtr-<version>-win64.zip` from [Releases](../../releases).
2. Extract it and double-click `swarmtr.exe`.
3. Paste your MATTER address. Done.

**Linux**
1. Download `swarmtr-<version>-linux.tar.gz`.
2. `tar xf swarmtr-*-linux.tar.gz && cd swarmtr`
3. `./swarmtr` and paste your address. Done.

**HiveOS** — flight sheet → Miner: **Custom** → Installation URL: the link to
`swarmtr-<version>.tar.gz`. Algorithm `matter`, wallet template `%WAL%`.

**Requirements:** an NVIDIA GPU and driver 525 or newer. No CUDA toolkit: NVIDIA's
runtime compiler ships in the download. AMD comes later.

## Run this first on a new rig

```
swarmtr --selftest
```

It trains nanos on your GPUs and compares the results with the reference trainer.
**Every card must print PASS.** A card that disagrees must not mine — its blocks
would be rejected by every node and its findings struck. SWARMTR refuses to mine
on a card that fails.

```
swarmtr --bench         nanos per second, per card
swarmtr --mine 1024     proof of training against a local target
swarmtr --list-devices
```

## Why a bit-exact kernel matters

Proof of Training only works because training is deterministic: a verifier
re-trains the block's one nano and checks the weights hash. If a GPU produced
even slightly different weights — a float's last bit, a reordered sum, a thread
race — its blocks would be invalid and two honest nodes could disagree.

So the kernel is integer-only, every sum runs in the same fixed index order as
the reference, and the output sum is done serially rather than as a warp
reduction, because a tree reduction gives a different answer.

Two checks hold that line, and both run in CI on every change:

```
swarmtr --emu-check       # the kernel on the CPU, against the reference
swarmtr --compile-check   # it compiles for sm_61 (GTX 10) through sm_120 (RTX 50)
```

`--emu-check` compiles **the same kernel source** the GPU runs for the host CPU,
runs one emulated block with a real thread per lane and a real barrier, and
compares every weights hash with the Rust reference in matter-network. It needs
no GPU, so a change that breaks consensus fails the build instead of reaching the
chain. Changing one gradient by one makes it fail.

## What's here

```
kernel/nano_core.h      the trainer: seeded init, fixed-point forward and backward,
                        weights hash. One block per nano, one thread per hidden unit.
kernel/shake.h          SHAKE256, shared by the host and GPU builds
kernel/prelude_cuda.h   GPU glue
kernel/entry_cuda.h     entry points
emu/emu.cpp             CPU emulator: the same kernel, real threads, real barriers
src/gpu.rs              NVRTC compile to native code, batch launches
src/job.rs              the flat dataset format both targets read
src/main.rs             selftest, bench, mine, emu-check, compile-check
packaging/              Windows, Linux and HiveOS packages
```

## Measured so far

| | |
|---|---|
| Kernel vs reference | **bit-identical** on 1, 8 and 64 threads |
| Compiles for | sm_61 → sm_120, no register spills (102 registers, 264 B shared) |
| Reference speed | 125 ms per nano on one CPU core |

GPU numbers come from your rigs — run `--bench` and they go here.

## Building from source

```
cargo build --release
cargo run --release -- --emu-check
```
