// SHAKE256 for the Matter nano kernel — portable CUDA-C++.
//
// Compiled two ways from this one source: by NVRTC for NVIDIA GPUs, and by a
// host C++ compiler for the emulator that checks it against the Rust reference
// in goof313/matter-network. Both must agree bit for bit.
//
// The prelude defines: u8 u32 u64, SW_DEVICE, SW_UNROLL, SW_CONST, SW_NOINLINE.

#define SW_RATE 136

SW_DEVICE u64 sh_rol64(u64 x, u32 s) { return (x << s) | (x >> (64u - s)); }

SW_CONST u64 sh_rc[24] = {
        0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull, 0x8000000080008000ull,
        0x000000000000808bull, 0x0000000080000001ull, 0x8000000080008081ull, 0x8000000000008009ull,
        0x000000000000008aull, 0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
        0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull, 0x8000000000008003ull,
        0x8000000000008002ull, 0x8000000000000080ull, 0x000000000000800aull, 0x800000008000000aull,
        0x8000000080008081ull, 0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull};

// Not inlined: one copy of the permutation keeps compiles fast. Inside, the
// state is copied to a literally-indexed local array so it lives in registers.
SW_NOINLINE void sh_keccakf(u64* io) {
    u64 st[25];
    SW_UNROLL
    for (int i = 0; i < 25; i++) st[i] = io[i];
    for (int r = 0; r < 24; r++) {
        u64 c0 = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20];
        u64 c1 = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21];
        u64 c2 = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22];
        u64 c3 = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23];
        u64 c4 = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24];
        u64 d0 = c4 ^ sh_rol64(c1, 1);
        u64 d1 = c0 ^ sh_rol64(c2, 1);
        u64 d2 = c1 ^ sh_rol64(c3, 1);
        u64 d3 = c2 ^ sh_rol64(c4, 1);
        u64 d4 = c3 ^ sh_rol64(c0, 1);
        st[0] ^= d0; st[1] ^= d1; st[2] ^= d2; st[3] ^= d3; st[4] ^= d4;
        st[5] ^= d0; st[6] ^= d1; st[7] ^= d2; st[8] ^= d3; st[9] ^= d4;
        st[10] ^= d0; st[11] ^= d1; st[12] ^= d2; st[13] ^= d3; st[14] ^= d4;
        st[15] ^= d0; st[16] ^= d1; st[17] ^= d2; st[18] ^= d3; st[19] ^= d4;
        st[20] ^= d0; st[21] ^= d1; st[22] ^= d2; st[23] ^= d3; st[24] ^= d4;
        u64 b0 = st[0];
        u64 b16 = sh_rol64(st[5], 36);
        u64 b7 = sh_rol64(st[10], 3);
        u64 b23 = sh_rol64(st[15], 41);
        u64 b14 = sh_rol64(st[20], 18);
        u64 b10 = sh_rol64(st[1], 1);
        u64 b1 = sh_rol64(st[6], 44);
        u64 b17 = sh_rol64(st[11], 10);
        u64 b8 = sh_rol64(st[16], 45);
        u64 b24 = sh_rol64(st[21], 2);
        u64 b20 = sh_rol64(st[2], 62);
        u64 b11 = sh_rol64(st[7], 6);
        u64 b2 = sh_rol64(st[12], 43);
        u64 b18 = sh_rol64(st[17], 15);
        u64 b9 = sh_rol64(st[22], 61);
        u64 b5 = sh_rol64(st[3], 28);
        u64 b21 = sh_rol64(st[8], 55);
        u64 b12 = sh_rol64(st[13], 25);
        u64 b3 = sh_rol64(st[18], 21);
        u64 b19 = sh_rol64(st[23], 56);
        u64 b15 = sh_rol64(st[4], 27);
        u64 b6 = sh_rol64(st[9], 20);
        u64 b22 = sh_rol64(st[14], 39);
        u64 b13 = sh_rol64(st[19], 8);
        u64 b4 = sh_rol64(st[24], 14);
        st[0] = b0 ^ (~b1 & b2);
        st[1] = b1 ^ (~b2 & b3);
        st[2] = b2 ^ (~b3 & b4);
        st[3] = b3 ^ (~b4 & b0);
        st[4] = b4 ^ (~b0 & b1);
        st[5] = b5 ^ (~b6 & b7);
        st[6] = b6 ^ (~b7 & b8);
        st[7] = b7 ^ (~b8 & b9);
        st[8] = b8 ^ (~b9 & b5);
        st[9] = b9 ^ (~b5 & b6);
        st[10] = b10 ^ (~b11 & b12);
        st[11] = b11 ^ (~b12 & b13);
        st[12] = b12 ^ (~b13 & b14);
        st[13] = b13 ^ (~b14 & b10);
        st[14] = b14 ^ (~b10 & b11);
        st[15] = b15 ^ (~b16 & b17);
        st[16] = b16 ^ (~b17 & b18);
        st[17] = b17 ^ (~b18 & b19);
        st[18] = b18 ^ (~b19 & b15);
        st[19] = b19 ^ (~b15 & b16);
        st[20] = b20 ^ (~b21 & b22);
        st[21] = b21 ^ (~b22 & b23);
        st[22] = b22 ^ (~b23 & b24);
        st[23] = b23 ^ (~b24 & b20);
        st[24] = b24 ^ (~b20 & b21);
        st[0] ^= sh_rc[r];
    }
    SW_UNROLL
    for (int i = 0; i < 25; i++) io[i] = st[i];
}

// ---------------------------------------------------------------- SHAKE256

struct sh_shake {
    u64 st[25];
    u32 pos;
};

SW_DEVICE void sh_shake_init(sh_shake* s) {
    SW_UNROLL
    for (int i = 0; i < 25; i++) s->st[i] = 0;
    s->pos = 0;
}

SW_DEVICE void sh_shake_byte(sh_shake* s, u8 b) {
    s->st[s->pos >> 3] ^= (u64)b << (8u * (s->pos & 7u));
    if (++s->pos == SW_RATE) {
        sh_keccakf(s->st);
        s->pos = 0;
    }
}

SW_DEVICE void sh_shake_bytes(sh_shake* s, const u8* d, u32 n) {
    for (u32 i = 0; i < n; i++) sh_shake_byte(s, d[i]);
}

#define SW_shake_str(s, lit) sh_shake_bytes((s), (const u8*)(lit), (u32)(sizeof(lit) - 1))

SW_DEVICE void sh_shake_words(sh_shake* s, const u32* w, u32 n) {
    for (u32 i = 0; i < n; i++) {
        sh_shake_byte(s, (u8)(w[i]));
        sh_shake_byte(s, (u8)(w[i] >> 8));
        sh_shake_byte(s, (u8)(w[i] >> 16));
        sh_shake_byte(s, (u8)(w[i] >> 24));
    }
}

SW_DEVICE void sh_shake_finish(sh_shake* s) {
    s->st[s->pos >> 3] ^= 0x1Full << (8u * (s->pos & 7u));
    s->st[(SW_RATE - 1) >> 3] ^= 0x80ull << (8u * ((SW_RATE - 1) & 7u));
    sh_keccakf(s->st);
    s->pos = 0;
}

SW_DEVICE u8 sh_squeeze_byte(sh_shake* s) {
    if (s->pos == SW_RATE) {
        sh_keccakf(s->st);
        s->pos = 0;
    }
    u8 b = (u8)(s->st[s->pos >> 3] >> (8u * (s->pos & 7u)));
    s->pos++;
    return b;
}

SW_DEVICE void sh_squeeze_bytes(sh_shake* s, u8* out, u32 n) {
    for (u32 i = 0; i < n; i++) out[i] = sh_squeeze_byte(s);
}

SW_DEVICE void sh_squeeze_words(sh_shake* s, u32* out, u32 n) {
    for (u32 i = 0; i < n; i++) {
        u32 b0 = sh_squeeze_byte(s), b1 = sh_squeeze_byte(s), b2 = sh_squeeze_byte(s), b3 = sh_squeeze_byte(s);
        out[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}
