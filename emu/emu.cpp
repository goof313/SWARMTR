// CPU emulator for the SWARMTR kernel.
//
// It compiles kernel/nano_core.h — the same source NVRTC compiles for the GPU —
// and runs one emulated block with a real thread per lane and a real barrier.
// Its output is compared against the Rust reference in matter-network, so a
// pass here means the kernel's arithmetic and its parallel decomposition both
// agree with consensus.
//
//   emu <job.bin> [threads]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "prelude_cpu.h"

std::barrier<>* sw_emu_bar = nullptr;
int sw_emu_slots[16] = {0};
thread_local u32 sw_emu_lane = 0;

#include "../kernel/shake.h"
#include "../kernel/nano_core.h"

template <typename T>
static void rd(FILE* f, T* p, size_t n) {
    if (fread(p, sizeof(T), n, f) != n) {
        fprintf(stderr, "short job file\n");
        exit(2);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: emu <job.bin> [threads]\n");
        return 2;
    }
    // The kernel is warp-synchronous: it runs with exactly SW_HIDDEN lanes, on
    // the GPU and here. The argument is accepted and ignored so the harness can
    // stay the same.
    (void)argc;
    const u32 threads = SW_HIDDEN;

    FILE* f = fopen(argv[1], "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    u32 hdr[5];
    rd(f, hdr, 5);
    int init_range;
    rd(f, &init_range, 1);
    u32 sched[4];
    rd(f, sched, 4);
    u32 n_rows = hdr[0], n_bits_total = hdr[1], n_nanos = hdr[2], steps = hdr[3], lr_shift = hdr[4];
    u32 val_shift = sched[0], eval_every = sched[1], decay_shift = sched[2], decay_every = sched[3];

    std::vector<u32> row_off(n_rows + 1), bits(n_bits_total);
    std::vector<int> value(n_rows);
    std::vector<u8> seeds((size_t)n_nanos * 32);
    rd(f, row_off.data(), row_off.size());
    rd(f, bits.data(), bits.size());
    rd(f, value.data(), value.size());
    rd(f, seeds.data(), seeds.size());
    fclose(f);

    sw_data d{row_off.data(), bits.data(), value.data(), n_rows};

    const size_t n_w1 = (size_t)SW_N_IN * SW_HIDDEN;
    std::vector<sw_w1> w1(n_w1);
    std::vector<int> tail(2 * SW_HIDDEN + 1);
    // Scratch the kernel needs: a permutation for the validation split, a visit
    // order, and the pairs the stopping rule judges on.
    std::vector<u32> scratch(SW_SCRATCH_WORDS(n_rows));

    std::barrier<> bar(threads);
    sw_emu_bar = &bar;

    for (u32 nano = 0; nano < n_nanos; nano++) {
        std::vector<std::thread> ts;
        u8 h[32];
        // Same trace the GPU writes, so the two can be compared stage by stage
        // against the reference rather than only at the final hash.
        std::vector<u32> trace(SW_TRACE_WORDS, 0);
        for (u32 t = 0; t < threads; t++) {
            ts.emplace_back([&, t] {
                sw_emu_lane = t;
                sw_train_nano(&d, seeds.data() + (size_t)nano * 32, steps, lr_shift, init_range, val_shift,
                              eval_every, decay_shift, decay_every, w1.data(), scratch.data(), t, h, tail.data(),
                              trace.data());
            });
        }
        for (auto& x : ts) x.join();

        for (int i = 0; i < 32; i++) printf("%02x", h[i]);
        printf("\n");
        if (getenv("SW_TRACE")) {
            printf("trace n_val %u n_pairs %u best_steps %u evals %u\n", trace[0], trace[1], trace[2], trace[3]);
            for (u32 k = 0; k < trace[3] && k < SW_TRACE_EVALS; k++)
                printf("  eval %u %d\n", trace[4 + 2 * k], (int)trace[5 + 2 * k]);
        }
        fflush(stdout);
    }
    return 0;
}
