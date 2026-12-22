# SWARMTR

The miner for [Matter Network](https://github.com/goof313/matter-network).

On Matter, **mining is training**. Your GPU trains small models — *nanos* —
against a disease target, and a nano whose trained weights hash below the
current target is a block. There is no hash puzzle: every GPU-second goes into
a model, and difficulty is the number of nano trainings the network performs per
block.

> **Status: Phase 3.** The kernel is written and proven to match the reference
> trainer bit for bit, and SWARMTR now mines against a live node: it asks for
> work, trains, and submits the nonce it finds. Point it at a node with
> `--node`. `--selftest`, `--bench` and `--mine` still work offline and are
> what a new rig should be checked with first.

## Dev fee: 2.5%

SWARMTR takes **2.5%** of mining effort for the author. One round in forty is
mined to the development address below instead of yours.

```
matter143v3t47m7r9543zrawy9963b91qmd9jc45ghc2vh92s3je3s2vs7txdndg
```

It is worth being precise about how that is paid, because it is unlike most
miners. Nothing is deducted from what you earn, and nothing is transferred
anywhere afterwards. Your address is bound into the seed of every nano your GPU
trains, so a block found during a fee round simply names the development
address as its miner, and the chain's own block reward pays it at the moment
that block confirms. There is no transfer transaction, no extra fee, nothing
for you to remit, and nothing SWARMTR has to be trusted to do later on.

It also cannot be turned against you. Re-pointing a block you found at another
address would change the nano's seed, which would invalidate every training
behind it — so the fee can only ever be taken as its own separate work, never
skimmed off yours.

Blocks are a lottery, so 2.5% of effort earns 2.5% of blocks on average, not one
block in forty exactly. The whole of the fee is
[`src/devfee.rs`](src/devfee.rs) — about thirty lines, and worth reading before
you run any miner, this one included.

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

Your address and the node to mine against are kept in `config.json` beside the
executable, and either can be overridden for one run with `--address` and
`--node`.

**Requirements:** an NVIDIA GPU and driver 525 or newer. No CUDA toolkit: NVIDIA's
runtime compiler ships in the download. AMD comes later.

**No macOS build, on purpose.** Mining here is CUDA, and no Mac has shipped with
an NVIDIA GPU since 2018, so a Mac binary would be a miner that cannot mine. The
code does build on macOS — the GPU driver is loaded at runtime, not linked — which
is exactly why one must not be published: it would run, find no card, and look
broken rather than inapplicable. If you are on a Mac and want to check the kernel
against the reference, build from source and run `--emu-check`, which needs no GPU
at all. Mining a Mac needs the AMD or Metal backend, not a Mac package.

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
| Kernel vs reference | **bit-identical**, in the emulator and on real Ampere and Turing cards |
| Compiles for | sm_61 (GTX 10) → sm_120 (RTX 50), no register spills |
| Shared memory | **32,768 bytes and zero barriers** — 2 nanos per Turing SM, 3 per Ampere SM |
| Measured on a 6-GPU rig | RTX A400 **111 nanos/s**, CMP 30HX **103 each** — 627 total |
| Reference speed | 38 ms per nano on one CPU core |

## Why the weights live in shared memory

The first version kept each nano's weights in global memory, and a 6-GPU rig
showed what that costs: the CMP 30HX cards ran at 7.4 nanos/s against an RTX
A400's 55.9, despite having 3.7x the cores. An instruction probe had already
measured why — those cards do random global reads at 0.15x the A400's rate,
while being 1.35x *faster* at arithmetic. The kernel was pointed at the one thing
they are bad at.

So the input layer is int16 and 32 KB in total, held in shared memory for the
whole of training: the loop never touches global memory. On the same rig that
took the CMPs from 7.4 to 51.4 nanos/s, and the A400 from 55.9 to 112.9.

The shape was chosen by measurement. Folding the fingerprint from 1024 bits to
512 cost a third of the accuracy, while cutting hidden units from 64 to 16 cost
2.7% — so the input stays wide and the hidden layer is narrow.

Then the rig showed a second limit: at 32,976 bytes a Turing SM could hold only
**one** nano, because it has 64 KB of shared memory, while Ampere's 100 KB held
three. The CMPs were starved of work by 208 bytes. So everything except the input
layer — the second layer, the biases, the hidden vector, the error — moved into
the lanes' registers and now travels between them by warp shuffle. Shared memory
is exactly **32,768 bytes**, two nanos fit in a Turing SM, and because the block
is 16 lanes of one warp, the kernel uses **no barriers at all**.

The rig confirmed it to the decimal — the CMPs doubled and the A400, which
already fitted three nanos per SM, did not move:

| nanos/s | weights in global | in shared | + registers and shuffles |
|---|---|---|---|
| RTX A400 (Ampere) | 55.9 | 112.9 | 111.4 |
| CMP 30HX (Turing) | 7.4 | 51.4 | **103.1** |
| 6-GPU rig | 92.8 | 370.0 | **626.8** |

A mining card NVIDIA deliberately hobbled now mines Matter as well as a
workstation card, which is the outcome worth having: cheap second-hand hardware
stays competitive instead of being locked out.

## Building from source

```
cargo build --release
cargo run --release -- --emu-check
```
