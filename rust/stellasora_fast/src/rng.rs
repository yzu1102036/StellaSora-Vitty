//! Fast, deterministic, stack-allocated PRNG (SplitMix64 + Xoshiro256++).

#[derive(Clone, Copy, Debug)]
pub struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    #[inline]
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let mut next = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let res = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    /// Uniform float in [0.0, 1.0).
    #[inline]
    pub fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    /// Uniform usize in [0, bound).
    #[inline]
    pub fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    /// Uniform usize in [lo, hi] inclusive.
    #[inline]
    pub fn gen_inclusive(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            return lo;
        }
        lo + self.gen_range(hi - lo + 1)
    }

    #[inline]
    pub fn binomial(&mut self, n: usize, p: f64) -> usize {
        let mut hits = 0usize;
        for _ in 0..n {
            if self.gen_f64() < p {
                hits += 1;
            }
        }
        hits
    }

    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }

    #[inline]
    pub fn choose_weighted_u32(&mut self, weights: &[u32]) -> usize {
        let total: u32 = weights.iter().copied().sum();
        if total == 0 {
            return 0;
        }
        let mut r = (self.next_u64() as u32) % total;
        for (i, &w) in weights.iter().enumerate() {
            if r < w {
                return i;
            }
            r -= w;
        }
        weights.len().saturating_sub(1)
    }

    #[inline]
    pub fn choose_weighted_f64(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().copied().filter(|&w| w > 0.0).sum();
        if total <= 0.0 {
            return 0;
        }
        let mut r = self.gen_f64() * total;
        for (i, &w) in weights.iter().enumerate() {
            if w <= 0.0 {
                continue;
            }
            if r < w {
                return i;
            }
            r -= w;
        }
        weights.len().saturating_sub(1)
    }
}
