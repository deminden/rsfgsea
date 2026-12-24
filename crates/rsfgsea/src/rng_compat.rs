//! Random number generators that reproduce fgsea, R and NumPy draw for draw.

use crate::keyword::keyword_enum;

/// MT19937 as in `boost::mt19937`, R and NumPy.
#[derive(Clone)]
pub struct Mt19937Compat {
    mt: [u32; 624],
    /// Output of the current state, tempered in one go.
    out: [u32; 624],
    idx: usize,
}

/// R's Mersenne-Twister stream after `set.seed()`.
pub struct RMt19937SeedCompat(Mt19937Compat);

/// R's L'Ecuyer-CMRG stream after `set.seed()`.
pub struct RLecuyerCmrgSeedCompat {
    s: [u32; 6],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RSampleKind {
    Rounding,
    #[default]
    Rejection,
}

keyword_enum!(RSampleKind as "sampleKind" { Rejection = "Rejection", Rounding = "Rounding" });

impl Mt19937Compat {
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1812433253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self::from_state(mt)
    }

    fn from_state(mt: [u32; 624]) -> Self {
        Self {
            mt,
            out: [0; 624],
            idx: 624,
        }
    }

    #[cold]
    #[inline(never)]
    fn twist(&mut self) {
        const N: usize = 624;
        const M: usize = 397;
        let mix = |high: u32, low: u32| {
            let y = (high & 0x8000_0000) | (low & 0x7FFF_FFFF);
            (y >> 1) ^ ((y & 1).wrapping_neg() & 0x9908_B0DF)
        };
        let mt = &mut self.mt;
        for i in 0..N - M {
            mt[i] = mt[i + M] ^ mix(mt[i], mt[i + 1]);
        }
        for i in N - M..N - 1 {
            mt[i] = mt[i + M - N] ^ mix(mt[i], mt[i + 1]);
        }
        mt[N - 1] = mt[M - 1] ^ mix(mt[N - 1], mt[0]);
        for (out, &state) in self.out.iter_mut().zip(self.mt.iter()) {
            let mut y = state;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9D2C_5680;
            y ^= (y << 15) & 0xEFC6_0000;
            *out = y ^ (y >> 18);
        }
        self.idx = 0;
    }

    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            self.twist();
        }
        let y = self.out[self.idx];
        self.idx += 1;
        y
    }
}

/// The numbers `1..=n` to sample from without replacement.
pub struct SamplePool {
    items: Vec<usize>,
    /// Slots changed by the running draw, to restore them afterwards.
    taken: Vec<usize>,
}

impl SamplePool {
    pub fn new(n: usize) -> Self {
        Self {
            items: (1..=n).collect(),
            taken: Vec::new(),
        }
    }
}

/// R's `unif_rand()` and the integer sampling built on it.
pub trait RUniform {
    /// One draw from `unif_rand()`.
    fn next_unif_r(&mut self) -> f64;

    fn rbits(&mut self, bits: i32) -> u64 {
        // R's rbits(): generate integer chunks from floor(unif_rand()*65536).
        let mut v: u64 = 0;
        let mut n = 0;
        while n <= bits {
            let v1 = (self.next_unif_r() * 65536.0).floor() as u64;
            v = 65536u64.wrapping_mul(v).wrapping_add(v1);
            n += 16;
        }
        if bits == 64 {
            v
        } else {
            let mask = (1u64 << bits) - 1;
            v & mask
        }
    }

    fn r_unif_index_rounding(&mut self, dn: u64) -> u64 {
        if dn == 0 {
            return 0;
        }
        let dv = (self.next_unif_r() * dn as f64).floor() as u64;
        dv.min(dn - 1)
    }

    fn r_unif_index_rejection(&mut self, dn: u64) -> u64 {
        if dn == 0 {
            return 0;
        }
        // R's `(int) ceil(log2(dn))`.
        let bits = (u64::BITS - (dn - 1).leading_zeros()) as i32;
        loop {
            let dv = self.rbits(bits);
            if dv < dn {
                return dv;
            }
        }
    }

    fn r_unif_index_with_kind(&mut self, dn: u64, sample_kind: RSampleKind) -> u64 {
        match sample_kind {
            RSampleKind::Rounding => self.r_unif_index_rounding(dn),
            RSampleKind::Rejection => self.r_unif_index_rejection(dn),
        }
    }

    fn sample_int_one_with_kind(&mut self, n: usize, sample_kind: RSampleKind) -> usize {
        (self.r_unif_index_with_kind(n as u64, sample_kind) + 1) as usize
    }

    #[cfg(test)]
    fn sample_int_no_replace_with_kind(
        &mut self,
        n: usize,
        size: usize,
        sample_kind: RSampleKind,
    ) -> Vec<usize> {
        let mut pool = SamplePool::new(n);
        let mut out = Vec::with_capacity(size);
        self.sample_from_pool(&mut pool, size, sample_kind, &mut out);
        out
    }

    /// `sample.int(n, size)` for the `n` of `pool`, which can be used again.
    fn sample_from_pool(
        &mut self,
        pool: &mut SamplePool,
        size: usize,
        sample_kind: RSampleKind,
        out: &mut Vec<usize>,
    ) {
        let SamplePool { items, taken } = pool;
        let n = items.len();
        assert!(
            size <= n,
            "sample_int_no_replace: size ({size}) must be <= n ({n})"
        );
        out.clear();
        taken.clear();

        // Mirrors R's do_sample() no-replacement path: at step i, draw
        // j in [0, n-i-1], output pool[j], then move pool[n-i-1] into j.
        for dn in (n - size + 1..=n).rev() {
            let j = self.r_unif_index_with_kind(dn as u64, sample_kind) as usize;
            out.push(items[j]);
            items[j] = items[dn - 1];
            taken.push(j);
        }
        for &j in taken.iter() {
            items[j] = j + 1;
        }
    }

    fn consume_sample_shuffle_with_kind(&mut self, n: usize, sample_kind: RSampleKind) {
        // Mirrors R's sample(1:n) uniform no-replacement path in do_sample():
        // draws R_unif_index(dn) for dn = n, n-1, ..., 1.
        for dn in (1..=n).rev() {
            let _ = self.r_unif_index_with_kind(dn as u64, sample_kind);
        }
    }
}

impl RMt19937SeedCompat {
    pub fn from_r_set_seed(seed: u32) -> Self {
        // Mirrors R's RNG_Init(MERSENNE_TWISTER, seed) path:
        // - 50 rounds of LCG scrambling
        // - fill 625 seed slots with the same LCG
        // - FixupSeeds(initial=1): i_seed[0] = 624
        let mut s = seed;
        for _ in 0..50 {
            s = s.wrapping_mul(69069).wrapping_add(1);
        }

        let mut i_seed = [0u32; 625];
        for slot in &mut i_seed {
            s = s.wrapping_mul(69069).wrapping_add(1);
            *slot = s;
        }
        i_seed[0] = 624;

        let mut mt = [0u32; 624];
        mt.copy_from_slice(&i_seed[1..]);
        Self(Mt19937Compat::from_state(mt))
    }
}

/// R's `fixup()`: keep draws away from exactly 0 and 1.
fn fixup(x: f64) -> f64 {
    const I2_32M1: f64 = 2.328_306_437_080_797e-10; // 1/(2^32 - 1)
    if x <= 0.0 {
        return 0.5 * I2_32M1;
    }
    if (1.0 - x) <= 0.0 {
        return 1.0 - 0.5 * I2_32M1;
    }
    x
}

impl RUniform for RMt19937SeedCompat {
    #[inline]
    fn next_unif_r(&mut self) -> f64 {
        let u = (self.0.next_u32() as f64) * 2.328_306_436_538_696_3e-10; // 1/2^32
        fixup(u)
    }
}

impl RLecuyerCmrgSeedCompat {
    pub fn from_r_set_seed(seed: u32) -> Self {
        // Mirrors R's RNG_Init(LECUYER_CMRG, seed) in RNG.c.
        const M2: u32 = 4_294_944_443;
        let mut s = seed;
        for _ in 0..50 {
            s = s.wrapping_mul(69069).wrapping_add(1);
        }
        let mut state = [0u32; 6];
        for slot in &mut state {
            s = s.wrapping_mul(69069).wrapping_add(1);
            while s >= M2 {
                s = s.wrapping_mul(69069).wrapping_add(1);
            }
            *slot = s;
        }
        Self { s: state }
    }
}

impl RUniform for RLecuyerCmrgSeedCompat {
    fn next_unif_r(&mut self) -> f64 {
        // Mirrors R's unif_rand() L'Ecuyer-CMRG branch in RNG.c.
        const M1: i64 = 4_294_967_087;
        const M2: i64 = 4_294_944_443;
        const NORMC: f64 = 2.328_306_549_295_728e-10;
        const A12: i64 = 1_403_580;
        const A13N: i64 = 810_728;
        const A21: i64 = 527_612;
        const A23N: i64 = 1_370_589;

        let mut p1 = A12 * self.s[1] as i64 - A13N * self.s[0] as i64;
        let k1 = p1 / M1;
        p1 -= k1 * M1;
        if p1 < 0 {
            p1 += M1;
        }
        self.s[0] = self.s[1];
        self.s[1] = self.s[2];
        self.s[2] = p1 as u32;

        let mut p2 = A21 * self.s[5] as i64 - A23N * self.s[3] as i64;
        let k2 = p2 / M2;
        p2 -= k2 * M2;
        if p2 < 0 {
            p2 += M2;
        }
        self.s[3] = self.s[4];
        self.s[4] = self.s[5];
        self.s[5] = p2 as u32;

        let z = if p1 > p2 { p1 - p2 } else { p1 - p2 + M1 };
        (z as f64) * NORMC
    }
}

/// Uniform integers in a fixed range, drawn like fgsea's `uid_wrapper`.
///
/// Keeps the rejection limit and a reciprocal, so repeated draws need no
/// division.
#[derive(Clone, Copy)]
pub struct UniformRange {
    from: usize,
    len: u32,
    limit: u32,
    reciprocal: u64,
}

impl UniformRange {
    #[inline(always)]
    pub fn new(from: usize, to: usize) -> Self {
        let len = (to - from + 1) as u32;
        Self {
            from,
            len,
            limit: u32::MAX - u32::MAX % len,
            // Wraps to 0 for `len == 1`, where every remainder is 0 anyway.
            reciprocal: (u64::MAX / u64::from(len)).wrapping_add(1),
        }
    }

    #[inline(always)]
    pub fn draw(&self, rng: &mut Mt19937Compat) -> usize {
        loop {
            let x = rng.next_u32();
            if x < self.limit {
                // Remainder by multiplication (Lemire, Kaser and Kurz, 2019).
                let fraction = self.reciprocal.wrapping_mul(u64::from(x));
                let rest = (u128::from(fraction) * u128::from(self.len)) >> 64;
                return self.from + rest as usize;
            }
        }
    }
}

/// One uniform integer in `[from, to]`.
#[inline(always)]
pub fn uid_wrapper(from: usize, to: usize, rng: &mut Mt19937Compat) -> usize {
    let len = (to - from + 1) as u32;
    let limit = u32::MAX - u32::MAX % len;
    loop {
        let x = rng.next_u32();
        if x < limit {
            return from + (x % len) as usize;
        }
    }
}

// Generates k unique integers in [a, b] (inclusive), preserving fgsea util.cpp behavior.
// Uses a stamp-based marker array to avoid per-call allocation of `used`.
pub fn combination(a: usize, b: usize, k: usize, rng: &mut Mt19937Compat) -> Vec<usize> {
    let n = b - a + 1;
    let mut v = Vec::with_capacity(k);

    // Thread-local stamp array to avoid allocating `used` every call.
    thread_local!(static COMB_MARKER: std::cell::RefCell<Option<(Vec<u32>, u32)>> = const { std::cell::RefCell::new(None) });

    COMB_MARKER.with(|marker| {
        let mut guard = marker.borrow_mut();
        let (marks, stamp_ref) = guard.get_or_insert_with(|| (vec![0u32; n.max(10000)], 0u32));

        // Resize if needed (shouldn't happen after first real call).
        if marks.len() < n {
            marks.resize(n, 0);
        }

        // Increment stamp; reset if overflow.
        let mut stamp = stamp_ref.wrapping_add(1);
        if stamp == 0 {
            marks.fill(0);
            stamp = 1;
        }
        *stamp_ref = stamp;

        if (k as f64) < (n as f64) / 2.0 {
            let range = UniformRange::new(a, b);
            for _ in 0..k {
                loop {
                    let x = range.draw(rng);
                    let idx = x - a;
                    if marks[idx] != stamp {
                        marks[idx] = stamp;
                        v.push(x);
                        break;
                    }
                }
            }
        } else {
            for r in (n - k)..n {
                let x = uid_wrapper(0, r, rng);
                if marks[x] != stamp {
                    marks[x] = stamp;
                    v.push(a + x);
                } else {
                    marks[r] = stamp;
                    v.push(a + r);
                }
            }
            // Fisher-Yates shuffle implemented explicitly for platform reproducibility.
            for i in (1..v.len()).rev() {
                let j = uid_wrapper(0, i, rng);
                v.swap(i, j);
            }
        }
    });

    v
}

#[cfg(test)]
mod tests {
    use super::{
        Mt19937Compat, RLecuyerCmrgSeedCompat, RMt19937SeedCompat, RSampleKind, RUniform,
        SamplePool, UniformRange, uid_wrapper,
    };

    #[test]
    fn uniform_range_matches_uid_wrapper() {
        for len in (1..200).chain([12_345, 1 << 20, (1 << 31) + 7, u32::MAX as usize]) {
            let range = UniformRange::new(3, 3 + len - 1);
            let mut a = Mt19937Compat::new(len as u32);
            let mut b = a.clone();
            for _ in 0..2_000 {
                assert_eq!(range.draw(&mut a), uid_wrapper(3, 3 + len - 1, &mut b));
            }
        }
    }

    #[test]
    fn r_seed_sequence_matches_sample_int_onee9_reference() {
        let cases = [
            (1u32, 66_608_964usize, 312_928_385usize),
            (42u32, 707_850_213usize, 155_243_673usize),
            (123u32, 161_401_295usize, 682_811_918usize),
            (999u32, 597_333_316usize, 406_641_223usize),
            (2026u32, 853_315_193usize, 601_901_350usize),
        ];
        for (seed, expected1, expected2) in cases {
            let mut r = RMt19937SeedCompat::from_r_set_seed(seed);
            let got1 = r.sample_int_one_with_kind(1_000_000_000, RSampleKind::Rejection);
            let got2 = r.sample_int_one_with_kind(1_000_000_000, RSampleKind::Rejection);
            assert_eq!(got1, expected1, "seed={seed}, first draw mismatch");
            assert_eq!(got2, expected2, "seed={seed}, second draw mismatch");
        }
    }

    #[test]
    fn r_seed_sequence_matches_fgsea_multilevel_group_order_then_seed() {
        // Reference from traced fgseaMultilevel run with set.seed(42), where:
        // 1) simple seed <- sample.int(1e9, 1) = 707850213
        // 2) indxs <- sample(1:2) consumes shuffle RNG draws
        // 3) multilevel seed <- sample.int(1e9, 1) = 608797924
        let mut r = RMt19937SeedCompat::from_r_set_seed(42);
        let simple_seed = r.sample_int_one_with_kind(1_000_000_000, RSampleKind::Rejection);
        assert_eq!(simple_seed, 707_850_213usize);
        r.consume_sample_shuffle_with_kind(2, RSampleKind::Rejection);
        let multilevel_seed = r.sample_int_one_with_kind(1_000_000_000, RSampleKind::Rejection);
        assert_eq!(multilevel_seed, 608_797_924usize);
    }

    #[test]
    fn rounding_sample_kind_matches_r_reference() {
        // Reference generated in R 4.4.3 with:
        // RNGkind("Mersenne-Twister", "Inversion", "Rounding")
        // set.seed(42); sample.int(1e9, 1)
        // set.seed(20260322); sample.int(1e9, 1); sample.int(20, 5)
        let mut seed42 = RMt19937SeedCompat::from_r_set_seed(42u32);
        assert_eq!(
            seed42.sample_int_one_with_kind(1_000_000_000, RSampleKind::Rounding),
            914_806_044usize
        );

        let mut seed20260322 = RMt19937SeedCompat::from_r_set_seed(20_260_322u32);
        assert_eq!(
            seed20260322.sample_int_one_with_kind(1_000_000_000, RSampleKind::Rounding),
            367_440_000usize
        );
        let mut seed20260322_fresh = RMt19937SeedCompat::from_r_set_seed(20_260_322u32);
        assert_eq!(
            seed20260322_fresh.sample_int_no_replace_with_kind(20, 5, RSampleKind::Rounding),
            vec![8usize, 9, 11, 17, 1]
        );
    }

    #[test]
    fn a_reused_pool_samples_like_a_new_one() {
        let mut a = RLecuyerCmrgSeedCompat::from_r_set_seed(3);
        let mut b = RLecuyerCmrgSeedCompat::from_r_set_seed(3);
        let mut pool = SamplePool::new(50);
        let mut out = Vec::new();
        for size in [50, 0, 7, 49, 1, 50] {
            a.sample_from_pool(&mut pool, size, RSampleKind::Rejection, &mut out);
            let expected = b.sample_int_no_replace_with_kind(50, size, RSampleKind::Rejection);
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn mt_sample_int_no_replace_matches_r_reference() {
        // Reference generated in R:
        // set.seed(707850213); sample.int(500, 14)
        let mut r = RMt19937SeedCompat::from_r_set_seed(707_850_213u32);
        let got = r.sample_int_no_replace_with_kind(500, 14, RSampleKind::Rejection);
        let expected = vec![
            427usize, 52, 329, 411, 196, 105, 4, 358, 27, 442, 164, 400, 429, 206,
        ];
        assert_eq!(got, expected);
    }

    #[test]
    fn mt_sample_int_no_replace_matches_small_r_reference() {
        // Reference generated in R:
        // set.seed(707850213); sample.int(20, 5); sample.int(20, 5)
        let mut r = RMt19937SeedCompat::from_r_set_seed(707_850_213u32);
        let got1 = r.sample_int_no_replace_with_kind(20, 5, RSampleKind::Rejection);
        let got2 = r.sample_int_no_replace_with_kind(20, 5, RSampleKind::Rejection);
        assert_eq!(got1, vec![11usize, 9, 4, 19, 18]);
        assert_eq!(got2, vec![6usize, 4, 16, 13, 14]);
    }

    #[test]
    fn lecuyer_sample_int_no_replace_matches_r_reference() {
        // Reference generated in R:
        // RNGkind("L'Ecuyer-CMRG"); set.seed(707850213); sample.int(500, 14)
        let mut r = RLecuyerCmrgSeedCompat::from_r_set_seed(707_850_213u32);
        let got = r.sample_int_no_replace_with_kind(500, 14, RSampleKind::Rejection);
        let expected = vec![
            440usize, 272, 418, 57, 391, 245, 150, 93, 488, 293, 232, 163, 212, 378,
        ];
        assert_eq!(got, expected);
    }

    #[test]
    fn lecuyer_rounding_sample_kind_matches_r_reference() {
        // Reference generated in R 4.4.3 with:
        // RNGkind("L'Ecuyer-CMRG", "Inversion", "Rounding")
        // set.seed(707850213); sample.int(500, 14)
        let mut r = RLecuyerCmrgSeedCompat::from_r_set_seed(707_850_213u32);
        let got = r.sample_int_no_replace_with_kind(500, 14, RSampleKind::Rounding);
        let expected = vec![
            156usize, 303, 190, 94, 372, 153, 461, 124, 77, 72, 90, 349, 311, 281,
        ];
        assert_eq!(got, expected);
    }
}
