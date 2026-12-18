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
    u32 threads = argc > 2 ? (u32)strtoul(argv[2], 0, 10) : SW_HIDDEN;
    if (threads < 1 || threads > SW_HIDDEN) threads = SW_HIDDEN;

    FILE* f = fopen(argv[1], "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    u32 hdr[5];
    rd(f, hdr, 5);
    int init_range;
    rd(f, &init_range, 1);
    u32 n_rows = hdr[0], n_bits_total = hdr[1], n_nanos = hdr[2], steps = hdr[3], lr_shift = hdr[4];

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
    std::vector<int> b1(SW_HIDDEN), w2(SW_HIDDEN);
    std::vector<u32> order(n_rows);
    int b2 = 0;
    int hv[SW_HIDDEN];
    long long err = 0;

    std::barrier<> bar(threads);
    sw_emu_bar = &bar;

    for (u32 nano = 0; nano < n_nanos; nano++) {
        std::vector<std::thread> ts;
        for (u32 t = 0; t < threads; t++) {
            ts.emplace_back([&, t] {
                sw_train_nano(&d, seeds.data() + (size_t)nano * 32, steps, lr_shift, init_range, w1.data(), b1.data(),
                              w2.data(), &b2, order.data(), hv, &err, t, threads);
            });
        }
        for (auto& x : ts) x.join();

        u8 h[32];
        sw_weights_hash(w1.data(), b1.data(), w2.data(), b2, h);
        for (int i = 0; i < 32; i++) printf("%02x", h[i]);
        printf("\n");
        fflush(stdout);
    }
    return 0;
}
