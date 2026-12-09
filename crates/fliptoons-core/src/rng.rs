#[inline]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    pub fn seed_from_u64(seed: u64) -> Self {
        let s0 = splitmix64(seed);
        let s1 = splitmix64(s0);
        let s2 = splitmix64(s1);
        let s3 = splitmix64(s2);
        Self { s: [s0, s1, s2, s3] }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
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
        result
    }

    #[inline]
    pub fn gen_range_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        // Fast Lemire nearly-divisionless bounded range for small bounds.
        let r = self.next_u64();
        ((r as u128 * bound as u128) >> 64) as usize
    }

    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let mut i = slice.len();
        while i > 1 {
            let j = self.gen_range_usize(i);
            i -= 1;
            slice.swap(i, j);
        }
    }
}

/// Deterministic split RNG separating market draws from per-round deck shuffles
/// so Common Random Numbers (CRN) evaluation can hold both streams identical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitRng {
    pub market_rng: Xoshiro256PlusPlus,
    pub flip_base_seed: u64,
}

impl SplitRng {
    pub fn new(market_seed: u64, flip_seed: u64) -> Self {
        Self {
            market_rng: Xoshiro256PlusPlus::seed_from_u64(market_seed),
            flip_base_seed: flip_seed,
        }
    }

    pub fn from_single_seed(seed: u64) -> Self {
        let market_seed = splitmix64(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        let flip_seed = splitmix64(seed ^ 0x5A5A_A5A5_0F0F_F0F0);
        Self::new(market_seed, flip_seed)
    }

    #[inline]
    pub fn flip_rng_for_round(&self, round: u32) -> Xoshiro256PlusPlus {
        let mixed = splitmix64(self.flip_base_seed ^ ((round as u64).wrapping_mul(0x9e3779b97f4a7c15)));
        Xoshiro256PlusPlus::seed_from_u64(mixed)
    }

    #[inline]
    pub fn flip_rng_for_seat(&self, round: u32, seat: u8) -> Xoshiro256PlusPlus {
        let key = ((round as u64) << 8) | (seat as u64);
        let mixed = splitmix64(self.flip_base_seed ^ splitmix64(key));
        Xoshiro256PlusPlus::seed_from_u64(mixed)
    }
}
