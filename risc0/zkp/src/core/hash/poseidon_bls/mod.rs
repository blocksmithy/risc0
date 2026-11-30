// Copyright 2026 RISC Zero, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! An implementation of Poseidon over the BLS12-381 scalar field, the SNARK-friendly
//! analogue of [`super::poseidon_254`] for a BLS12-381 Groth16 wrap. Parameters (width
//! t = 3, S-box x^5, 4 full / 57 partial / 4 full rounds, security level M = 128) and the
//! round constants / MDS are the published IAIK hadeshash `poseidonperm_x5_255_3` reference;
//! see `consts`. Used by the `identity_bls` recursion step.

mod consts;

use std::rc::Rc;

use ff::{Field, PrimeField};
use risc0_core::field::{
    baby_bear::{BabyBear, BabyBearElem, BabyBearExtElem},
    Elem, ExtElem,
};

use self::consts::{Fr, FrRepr, CELLS, ROUNDS_HALF_FULL, ROUNDS_PARTIAL};

use super::{HashFn, HashSuite, Rng, RngFactory};
use crate::core::digest::Digest;

fn add_round_constants(cells: &mut [Fr; CELLS], round: usize) {
    for (i, cell) in cells.iter_mut().enumerate() {
        *cell += consts::round_constants()[round * CELLS + i];
    }
}

fn sbox(x: Fr) -> Fr {
    let x2 = x * x;
    let x4 = x2 * x2;
    x4 * x
}

fn do_full_sboxes(cells: &mut [Fr; CELLS]) {
    for cell in cells.iter_mut() {
        *cell = sbox(*cell);
    }
}

fn do_partial_sboxes(cells: &mut [Fr; CELLS]) {
    cells[0] = sbox(cells[0]);
}

fn multiply_by_mds(cells: &mut [Fr; CELLS]) {
    let old_cells = *cells;
    for (i, cell) in cells.iter_mut().enumerate() {
        let mut tot = Fr::ZERO;
        for (j, old_cell) in old_cells.iter().enumerate() {
            tot += consts::mds()[i * CELLS + j] * *old_cell;
        }
        *cell = tot;
    }
}

fn full_round(cells: &mut [Fr; CELLS], round: usize) {
    add_round_constants(cells, round);
    do_full_sboxes(cells);
    multiply_by_mds(cells);
}

fn partial_round(cells: &mut [Fr; CELLS], round: usize) {
    add_round_constants(cells, round);
    do_partial_sboxes(cells);
    multiply_by_mds(cells);
}

fn poseidon_mix(cells: &mut [Fr; CELLS]) {
    let mut round = 0;
    for _i in 0..ROUNDS_HALF_FULL {
        full_round(cells, round);
        round += 1;
    }
    for _i in 0..ROUNDS_PARTIAL {
        partial_round(cells, round);
        round += 1;
    }
    for _i in 0..ROUNDS_HALF_FULL {
        full_round(cells, round);
        round += 1;
    }
}

/// A hash implementation for Poseidon in a Snark friendly field
struct PoseidonBlsHashFn;

/// Returns the field representation of a given digest.
pub fn digest_to_fr(digest: &Digest) -> Fr {
    let mut repr: FrRepr = FrRepr::default();
    repr.as_mut().clone_from_slice(digest.as_bytes());
    Fr::from_repr_vartime(repr).unwrap()
}

fn fr_to_digest(fr: &Fr) -> Digest {
    let repr = fr.to_repr();
    Digest::try_from(repr.as_ref()).unwrap()
}

fn unpadded_hash<'a, I>(iter: I) -> Digest
where
    I: Iterator<Item = &'a BabyBearElem>,
{
    let mut cells = [Fr::ZERO; CELLS];
    let mut mul = Fr::ONE;
    let mut idx = 1;
    let mut count = 0;
    let p = Fr::from(15 * (1 << 27) + 1);
    for val in iter {
        cells[idx] += mul * Fr::from(val.as_u32() as u64);
        mul *= p;
        count += 1;
        if count == 8 {
            mul = Fr::ONE;
            count = 0;
            idx += 1;
        }
        if idx == 3 {
            poseidon_mix(&mut cells);
            cells[1] = Fr::ZERO;
            cells[2] = Fr::ZERO;
            idx = 1;
        }
    }
    if idx != 1 || count != 0 {
        poseidon_mix(&mut cells);
    }
    fr_to_digest(&cells[0])
}

impl HashFn<BabyBear> for PoseidonBlsHashFn {
    fn hash_pair(&self, a: &Digest, b: &Digest) -> Box<Digest> {
        let mut cells = [Fr::ZERO; CELLS];
        cells[1] = digest_to_fr(a);
        cells[2] = digest_to_fr(b);
        poseidon_mix(&mut cells);
        Box::new(fr_to_digest(&cells[0]))
    }

    fn hash_elem_slice(&self, slice: &[BabyBearElem]) -> Box<Digest> {
        Box::new(unpadded_hash(slice.iter()))
    }

    fn hash_ext_elem_slice(&self, slice: &[BabyBearExtElem]) -> Box<Digest> {
        Box::new(unpadded_hash(
            slice.iter().flat_map(|ee| ee.subelems().iter()),
        ))
    }

    fn is_digest_valid(&self, digest: &Digest) -> bool {
        let mut repr: FrRepr = FrRepr::default();
        repr.as_mut().clone_from_slice(digest.as_bytes());
        Fr::from_repr_vartime(repr).is_some()
    }
}

/// An rng implementation for Poseidon in a Snark friendly field
struct PoseidonBlsRng {
    // The cells of the sponge
    cells: [Fr; CELLS],
}

impl PoseidonBlsRng {
    fn new() -> Self {
        Self {
            cells: [Fr::ZERO; CELLS],
        }
    }
}

impl Rng<BabyBear> for PoseidonBlsRng {
    fn mix(&mut self, val: &Digest) {
        self.cells[1] += digest_to_fr(val);
        poseidon_mix(&mut self.cells);
    }

    fn random_bits(&mut self, bits: usize) -> u32 {
        let mut source = self.cells[2];
        poseidon_mix(&mut self.cells);
        let mut out: u32 = 0;
        let div2 = Fr::from(2).invert().unwrap();
        for i in 0..bits {
            let low_bit = source.is_odd().unwrap_u8();
            out |= (low_bit as u32) << i;
            source -= Fr::from(low_bit as u64);
            source *= div2;
        }
        out
    }

    fn random_elem(&mut self) -> BabyBearElem {
        let mut source = self.cells[2];
        poseidon_mix(&mut self.cells);
        let mut out = BabyBearElem::ZERO;
        let div2 = Fr::from(2).invert().unwrap();
        let mul2 = BabyBearElem::from(2u32);
        let mut mul = BabyBearElem::ONE;
        for _ in 0..160 {
            let low_bit = source.is_odd().unwrap_u8();
            source -= Fr::from(low_bit as u64);
            source *= div2;
            out += mul * BabyBearElem::from(low_bit as u32);
            mul *= mul2;
        }
        out
    }

    fn random_ext_elem(&mut self) -> BabyBearExtElem {
        risc0_core::field::ExtElem::from_subelems((0..4).map(|_| self.random_elem()))
    }
}

struct PoseidonRngFactory;

impl RngFactory<BabyBear> for PoseidonRngFactory {
    fn new_rng(&self) -> Box<dyn Rng<BabyBear>> {
        Box::new(PoseidonBlsRng::new())
    }
}

/// A hash suite of the SNARK-friendly version of Poseidon
pub struct PoseidonBlsHashSuite;

impl PoseidonBlsHashSuite {
    /// Construct a new PoseidonBlsHashSuite
    pub fn new_suite() -> HashSuite<BabyBear> {
        HashSuite {
            name: "poseidon_bls".into(),
            hashfn: Rc::new(PoseidonBlsHashFn {}),
            rng: Rc::new(PoseidonRngFactory {}),
        }
    }
}

#[cfg(test)]
mod tests {
    use test_log::test;

    use super::*;

    /// Validates the permutation against the canonical IAIK hadeshash known-answer
    /// vector for `poseidonperm_x5_255_3` (BLS12-381 Fr, t=3, alpha=5, M=128):
    /// `perm([0,1,2])`. This is the cross-language correctness anchor shared with
    /// the Go in-circuit hash; see stark-to-snark-bls/prototype/poseidon_bls/.
    #[test]
    fn poseidon_bls_golden_vector() {
        let mut cells = [Fr::from(0u64), Fr::from(1u64), Fr::from(2u64)];
        poseidon_mix(&mut cells);
        // Expected outputs (hadeshash test_vectors.txt) as decimal field elements.
        let expected = [
            "18456658763349757341014058622209659766100673761449600566550821987295786346378",
            "37068251774887509885063625701815026138353041152735229476479055620962268601796",
            "26763157702141528937904191329664859174584798817251788852101947537759678822298",
        ];
        for (cell, exp) in cells.iter().zip(expected.iter()) {
            assert_eq!(*cell, Fr::from_str_vartime(exp).unwrap());
        }
    }

    /// Known-answer test for the full hash + Fiat-Shamir RNG surface
    /// (`hash_elem_slice`, `hash_pair`, `mix`, `random_elem`, `random_bits`,
    /// `random_ext_elem`). The expected values are anchored independently of this
    /// implementation: they were reproduced by an external reference implementation of the
    /// same `poseidonperm_x5_255_3` permutation (the in-circuit Go port in
    /// stark-to-snark-bls), which is itself validated against the published hadeshash
    /// known-answer vector (see `poseidon_bls_golden_vector`). Digests print little-endian
    /// (the field repr), so the hex strings are the canonical byte representation.
    #[test]
    fn poseidon_bls_hash_and_rng_kat() {
        use risc0_core::field::ExtElem;

        use crate::core::digest::Digest;

        fn from_hex(s: &str) -> Digest {
            let mut b = [0u8; 32];
            for (i, byte) in b.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
            }
            Digest::from_bytes(b)
        }

        let hasher = PoseidonBlsHashFn {};

        // hash_elem_slice over BabyBear [0, 1, ..., 9] (exercises base-p packing).
        let elems: Vec<BabyBearElem> = (0u32..10).map(BabyBearElem::from).collect();
        assert_eq!(
            *hasher.hash_elem_slice(&elems),
            from_hex("73f0e322a6016b05be6c8437afd59fe2f0a1c3c5b5b85a4a556edcfac8b4f401"),
        );

        // hash_pair on digests whose `digest_to_fr` values are 7 and 9.
        assert_eq!(
            *hasher.hash_pair(
                &Digest::new([7, 0, 0, 0, 0, 0, 0, 0]),
                &Digest::new([9, 0, 0, 0, 0, 0, 0, 0]),
            ),
            from_hex("4cf11734b828e04eb3192b1a70896d4f11261ced59b71284a5f9bcd0a6aed631"),
        );

        // Fiat-Shamir RNG: fresh sponge, absorb digest 7, then draw.
        let mut rng = PoseidonBlsRng::new();
        rng.mix(&Digest::new([7, 0, 0, 0, 0, 0, 0, 0]));
        assert_eq!(rng.random_elem().as_u32(), 1300068026);
        assert_eq!(rng.random_elem().as_u32(), 184628157);
        assert_eq!(rng.random_bits(20), 952557);
        let ext: Vec<u32> = rng
            .random_ext_elem()
            .subelems()
            .iter()
            .map(|e| e.as_u32())
            .collect();
        assert_eq!(ext, [841616115, 60504970, 1475700026, 713203128]);
    }
}
