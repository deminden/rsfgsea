use crate::rng_compat::Mt19937Compat;
use std::collections::HashSet;
use std::ops::{Add, AddAssign, Neg};

// These helpers intentionally mirror CPython/NumPy behavior for blitz reference parity.
// Pathway ordering, random draws, and floating-point reductions are part of the mode contract.
/// A value with the hash CPython gives it under `PYTHONHASHSEED=0`.
pub(super) trait PythonHash: Eq {
    fn python_hash(&self) -> usize;
}

impl PythonHash for String {
    fn python_hash(&self) -> usize {
        python_ascii_hash_seed0(self) as usize
    }
}

impl PythonHash for usize {
    fn python_hash(&self) -> usize {
        *self
    }
}

/// A set that iterates in the order of a CPython `set` with the same history.
#[derive(Clone)]
pub(super) struct PythonSet<T> {
    table: Vec<Option<(usize, T)>>,
    used: usize,
}

pub(super) type PythonStringSet = PythonSet<String>;
pub(super) type PythonIntSet = PythonSet<usize>;

impl<T> FromIterator<T> for PythonSet<T>
where
    T: PythonHash,
{
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Self {
        let mut set = Self::new();
        for value in values {
            set.insert(value);
        }
        set
    }
}

impl<T: PythonHash> PythonSet<T> {
    pub(super) fn new() -> Self {
        Self {
            table: empty_table(8),
            used: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.used
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &T> {
        self.table.iter().flatten().map(|(_, value)| value)
    }

    pub(super) fn contains(&self, value: &T) -> bool {
        self.table[self.find_slot(value.python_hash(), value)].is_some()
    }

    /// Empty the set and return it to its initial size.
    pub(super) fn reset(&mut self) {
        self.table.truncate(8);
        self.table.fill_with(|| None);
        self.used = 0;
    }

    pub(super) fn insert(&mut self, value: T) {
        let hash = value.python_hash();
        let slot = self.find_slot(hash, &value);
        if self.table[slot].is_some() {
            return;
        }
        self.table[slot] = Some((hash, value));
        self.used += 1;
        if self.used * 5 >= (self.table.len() - 1) * 3 {
            self.grow();
        }
    }

    /// Slot that holds `value`, or the empty slot where it belongs.
    #[inline]
    fn find_slot(&self, hash: usize, value: &T) -> usize {
        let mask = self.table.len() - 1;
        let mut slot = hash & mask;
        let mut perturb = hash;
        loop {
            let probes = if slot + 9 <= mask { 9 } else { 0 };
            let run = &self.table[slot..=slot + probes];
            let found = run.iter().position(|entry| match entry {
                Some((other_hash, other)) => *other_hash == hash && other == value,
                None => true,
            });
            if let Some(offset) = found {
                return slot + offset;
            }
            perturb >>= 5;
            slot = ((slot + probes) * 5 + 1 + perturb) & mask;
        }
    }

    fn grow(&mut self) {
        let min_used = self.used * if self.used > 50_000 { 2 } else { 4 };
        let new_size = (min_used + 1).next_power_of_two().max(8);
        let old = std::mem::replace(&mut self.table, empty_table(new_size));
        for (hash, value) in old.into_iter().flatten() {
            let slot = self.find_slot(hash, &value);
            self.table[slot] = Some((hash, value));
        }
    }
}

impl PythonStringSet {
    /// `self & other`, in the order CPython builds it by walking `self`.
    pub(super) fn intersection(&self, other: &HashSet<String>) -> Vec<String> {
        let common: Self = self
            .iter()
            .filter(|value| other.contains(*value))
            .cloned()
            .collect();
        common.iter().cloned().collect()
    }
}

fn empty_table<T>(size: usize) -> Vec<Option<(usize, T)>> {
    std::iter::repeat_with(|| None).take(size).collect()
}

pub(super) fn python_ascii_hash_seed0(value: &str) -> u64 {
    let mut hash = siphash13_seed0(value.as_bytes());
    if hash == u64::MAX {
        hash = u64::MAX - 1;
    }
    hash
}

fn siphash13_seed0(data: &[u8]) -> u64 {
    let mut v0 = 0x736f_6d65_7073_6575_u64;
    let mut v1 = 0x646f_7261_6e64_6f6d_u64;
    let mut v2 = 0x6c79_6765_6e65_7261_u64;
    let mut v3 = 0x7465_6462_7974_6573_u64;

    let (chunks, remainder) = data.as_chunks::<8>();
    for chunk in chunks {
        let m = u64::from_le_bytes(*chunk);
        v3 ^= m;
        sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
    }

    let mut b = (data.len() as u64) << 56;
    for (idx, byte) in remainder.iter().enumerate() {
        b |= (*byte as u64) << (8 * idx);
    }
    v3 ^= b;
    sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^= b;

    v2 ^= 0xff;
    for _ in 0..3 {
        sip_round(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    v0 ^ v1 ^ v2 ^ v3
}

fn sip_round(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = v1.rotate_left(13);
    *v1 ^= *v0;
    *v0 = v0.rotate_left(32);

    *v2 = v2.wrapping_add(*v3);
    *v3 = v3.rotate_left(16);
    *v3 ^= *v2;

    *v0 = v0.wrapping_add(*v3);
    *v3 = v3.rotate_left(21);
    *v3 ^= *v0;

    *v2 = v2.wrapping_add(*v1);
    *v1 = v1.rotate_left(17);
    *v1 ^= *v2;
    *v2 = v2.rotate_left(32);
}

/// NumPy's legacy `RandomState` draws on top of MT19937.
#[derive(Clone)]
pub(super) struct NumpyMt19937(Mt19937Compat);

impl NumpyMt19937 {
    pub(super) fn new(seed: u32) -> Self {
        Self(Mt19937Compat::new(seed))
    }

    #[cfg(test)]
    fn random_interval(&mut self, max: usize) -> usize {
        let mask = (max + 1).next_power_of_two() as u32 - 1;
        self.random_interval_with_mask(max, mask)
    }

    #[cfg(test)]
    fn random_interval_with_mask(&mut self, max: usize, mask: u32) -> usize {
        loop {
            let value = self.0.next_u32() & mask;
            if value <= max as u32 {
                return value as usize;
            }
        }
    }

    #[cfg(test)]
    pub(super) fn choice_without_replacement(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut values: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.random_interval(i);
            values.swap(i, j);
        }
        values.truncate(k);
        values
    }

    /// First `k` items of a shuffled `0..n`, written into `values`.
    ///
    /// NumPy swaps item `i` with a random item up to `i`, for `i` from the last
    /// one down. `partners` is a work buffer for those random items.
    pub(super) fn choice_without_replacement_into<'a>(
        &mut self,
        n: u32,
        k: usize,
        values: &'a mut Vec<u32>,
        partners: &mut Vec<u32>,
    ) -> &'a [u32] {
        values.clear();
        values.extend(0..n);
        let n = n as usize;
        partners.resize(n, 0);

        // Masked draws above `i` are rejected. Overwriting the slot until one
        // fits avoids a branch that is close to a coin flip.
        let mut i = n.saturating_sub(1);
        while i > 0 {
            let mask = (i + 1).next_power_of_two() - 1;
            let same_mask_above = mask >> 1;
            while i > same_mask_above {
                let value = self.0.next_u32() & mask as u32;
                partners[i] = value;
                i -= usize::from(value as usize <= i);
            }
        }

        // Items swapped behind `k` are never read again, so only move the
        // other half of those swaps.
        let kept = k.min(n);
        for i in (kept.max(1)..n).rev() {
            values[partners[i] as usize] = values[i];
        }
        for i in (1..kept).rev() {
            values.swap(i, partners[i] as usize);
        }
        values.truncate(k);
        values
    }

    fn next_f64(&mut self) -> f64 {
        let a = (self.0.next_u32() >> 5) as f64;
        let b = (self.0.next_u32() >> 6) as f64;
        (a * 67_108_864.0 + b) / 9_007_199_254_740_992.0
    }

    pub(super) fn standard_normals(&mut self, n: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let mut r2 = 2.0;
            let mut x1 = 0.0;
            let mut x2 = 0.0;
            while r2 >= 1.0 || r2 == 0.0 {
                x1 = 2.0 * self.next_f64() - 1.0;
                x2 = 2.0 * self.next_f64() - 1.0;
                r2 = x1 * x1 + x2 * x2;
            }
            let f = (-2.0 * r2.ln() / r2).sqrt();
            out.push(f * x2);
            if out.len() < n {
                out.push(f * x1);
            }
        }
        out
    }
}

#[allow(clippy::approx_constant, clippy::excessive_precision)]
pub(super) fn numpy_log_f32(x_in: f32) -> f32 {
    const P0: f32 = 0.000_000_000_000_000_000_000e0_f32;
    const P1: f32 = 9.999_999_999_999_999e-1_f32;
    const P2: f32 = 2.112_677_543_073_053_f32;
    const P3: f32 = 1.480_000_633_576_506_6_f32;
    const P4: f32 = 3.808_837_741_388_408e-1_f32;
    const P5: f32 = 2.589_979_117_907_922_7e-2_f32;
    const Q0: f32 = 1.000_000_000_000_000_000_000e0_f32;
    const Q1: f32 = 2.612_677_543_073_109_f32;
    const Q2: f32 = 2.453_006_071_784_736_4_f32;
    const Q3: f32 = 9.864_942_958_519_419e-1_f32;
    const Q4: f32 = 1.546_476_374_983_906_7e-1_f32;
    const Q5: f32 = 5.875_095_403_124_574e-3_f32;
    const LOGE2: f32 = 0.693_147_180_559_945_3_f32;
    const SQRT1_2: f32 = 0.707_106_781_186_547_6_f32;

    if x_in.is_nan() {
        return f32::NAN;
    }
    if x_in == f32::INFINITY {
        return f32::INFINITY;
    }
    if x_in == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x_in < 0.0 {
        return -f32::NAN;
    }
    if x_in < f32::MIN_POSITIVE {
        return x_in.ln();
    }

    let bits = x_in.to_bits();
    let mut exponent = (((bits >> 23) & 0xff) as i32 - 0x7e) as f32;
    let mut x = f32::from_bits((bits & 0x007f_ffff) | 0x3f00_0000);

    if x <= SQRT1_2 {
        x += x;
        exponent -= 1.0;
    }
    x -= 1.0;

    let mut num_poly = P5.mul_add(x, P4);
    num_poly = num_poly.mul_add(x, P3);
    num_poly = num_poly.mul_add(x, P2);
    num_poly = num_poly.mul_add(x, P1);
    num_poly = num_poly.mul_add(x, P0);

    let mut denom_poly = Q5.mul_add(x, Q4);
    denom_poly = denom_poly.mul_add(x, Q3);
    denom_poly = denom_poly.mul_add(x, Q2);
    denom_poly = denom_poly.mul_add(x, Q1);
    denom_poly = denom_poly.mul_add(x, Q0);

    exponent.mul_add(LOGE2, num_poly / denom_poly)
}

/// `numpy.sum` over a contiguous array, rounding included.
pub(super) fn numpy_pairwise_sum<T>(values: &[T]) -> T
where
    T: Copy + Default + Add<Output = T> + AddAssign + Neg<Output = T>,
{
    const PW_BLOCKSIZE: usize = 128;
    let n = values.len();
    if n > PW_BLOCKSIZE {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        return numpy_pairwise_sum(&values[..n2]) + numpy_pairwise_sum(&values[n2..]);
    }
    let (blocks, rest) = values.as_chunks::<8>();
    let mut res = -T::default();
    if let Some((first, blocks)) = blocks.split_first() {
        let mut r = *first;
        for block in blocks {
            for (sum, &value) in r.iter_mut().zip(block) {
                *sum += value;
            }
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    }
    for &value in rest {
        res += value;
    }
    res
}

pub(super) fn numpy_hit_score_sum(values: &[f64]) -> f64 {
    if values.len() == 7 {
        (values[0] + (values[1] + values[2])) + ((values[3] + values[4]) + (values[5] + values[6]))
    } else {
        numpy_pairwise_sum(values)
    }
}
