// Copyright 2025 RISC Zero, Inc.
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

//! Native verifier for the BLS12-381 Groth16 (+ one bsb22 Pedersen commitment) proofs produced by
//! the `identity_bls` recursion path's gnark prover (`groth16bls`). It mirrors gnark's
//! `backend/groth16/bls12-381` `Verify` byte-for-byte:
//!
//! 1. subgroup checks on every proof point (`from_compressed`);
//! 2. commitment challenge  h_j = fr.Hash( commitment_j ‖ committed_publics , "bsb22-commitment" )
//!    with fr.Hash = reduce_be( expand_message_xmd(SHA-256, ·, L=48) );
//! 3. PoK pairing (nC=1, fold = identity):  e(C, GSigmaNeg) · e(pok, G) == 1 ;
//! 4. kSum = K[0] + Σ publicExt[i]·K[i+1] + C   (publicExt = public ‖ [h_0]);
//! 5. main pairing:  e(A,B) · e(C, −δ) · e(kSum, −γ) == e(α, β).
//!
//! Inputs are the Cardano-v2 byte format (Zcash/IETF compressed points) that the zkcrypto
//! `bls12_381` crate decodes natively. Validated against real gnark proofs.

use alloc::vec::Vec;

use anyhow::{anyhow, bail, Result};
use bls12_381::{
    multi_miller_loop, pairing, G1Affine, G1Projective, G2Affine, G2Prepared, Gt, Scalar,
};
use group::Curve;
use risc0_zkp::core::digest::Digest as R0Digest;
use sha2::{Digest, Sha256};

/// INSECURE dev verifying key (Cardano-v2 bytes) for the `identity_bls` Groth16 circuit, produced
/// by `groth16bls setup --dev`. Its toxic waste is known — for RISC0 dev mode only. The production
/// (Phase-2 ceremony) VK must replace this before any non-dev use.
pub const DEV_VERIFYING_KEY: &[u8] = include_bytes!("../testdata/bls/vk.cardano.bin");

/// BLS12-381 Groth16 verifying key (Cardano-v2 bytes) from the `small-ceremony-2026-06` Phase-2 MPC
/// ceremony: 10 participants, sealed with a Cardano mainnet block-hash beacon. The production key
/// `groth16bls` uses by default; install it on a verifier via
/// `Groth16BlsReceiptVerifierParameters::small_ceremony_2026_06`.
pub const SMALL_CEREMONY_2026_06_VERIFYING_KEY: &[u8] = &[
    0x98, 0xa2, 0xf4, 0x27, 0x21, 0x2c, 0x1c, 0x11, 0x1b, 0xa2, 0x13, 0x05, 0x1c, 0xff, 0x78, 0x19,
    0xf7, 0x32, 0x62, 0x0d, 0x2d, 0xfc, 0x70, 0xda, 0xb8, 0xfe, 0x63, 0x18, 0x11, 0x75, 0x1a, 0xda,
    0x13, 0xc9, 0x1e, 0xc9, 0x47, 0xaa, 0x74, 0xc4, 0xc1, 0xc5, 0xb9, 0x5d, 0x22, 0x13, 0xf9, 0x19,
    0xaf, 0x0b, 0xc2, 0xce, 0xe6, 0xcf, 0xa4, 0x6a, 0x28, 0x14, 0xfb, 0x2c, 0xbf, 0x0f, 0xe7, 0x1a,
    0xe6, 0x1f, 0x99, 0x0a, 0xff, 0xcf, 0x94, 0xec, 0xd9, 0x26, 0xe9, 0x48, 0x05, 0xb8, 0xa9, 0xea,
    0xf0, 0x4c, 0xcc, 0x89, 0xb8, 0xd2, 0x0b, 0xaa, 0xb4, 0xe0, 0x2e, 0x2e, 0xac, 0x9b, 0xcb, 0xc7,
    0x12, 0xb3, 0x93, 0x38, 0x40, 0x39, 0x10, 0x28, 0x02, 0xf8, 0xb5, 0x3e, 0xc5, 0x64, 0x21, 0xf9,
    0x8c, 0x19, 0xcd, 0x90, 0x8d, 0x9b, 0x2e, 0x74, 0xc7, 0x0a, 0x33, 0x26, 0x15, 0x79, 0xe1, 0x6b,
    0x52, 0xfc, 0x27, 0x14, 0x44, 0xc9, 0xff, 0x25, 0x11, 0x4b, 0xb1, 0x5a, 0xf6, 0xd0, 0xec, 0xda,
    0x93, 0xe0, 0x2b, 0x60, 0x52, 0x71, 0x9f, 0x60, 0x7d, 0xac, 0xd3, 0xa0, 0x88, 0x27, 0x4f, 0x65,
    0x59, 0x6b, 0xd0, 0xd0, 0x99, 0x20, 0xb6, 0x1a, 0xb5, 0xda, 0x61, 0xbb, 0xdc, 0x7f, 0x50, 0x49,
    0x33, 0x4c, 0xf1, 0x12, 0x13, 0x94, 0x5d, 0x57, 0xe5, 0xac, 0x7d, 0x05, 0x5d, 0x04, 0x2b, 0x7e,
    0x02, 0x4a, 0xa2, 0xb2, 0xf0, 0x8f, 0x0a, 0x91, 0x26, 0x08, 0x05, 0x27, 0x2d, 0xc5, 0x10, 0x51,
    0xc6, 0xe4, 0x7a, 0xd4, 0xfa, 0x40, 0x3b, 0x02, 0xb4, 0x51, 0x0b, 0x64, 0x7a, 0xe3, 0xd1, 0x77,
    0x0b, 0xac, 0x03, 0x26, 0xa8, 0x05, 0xbb, 0xef, 0xd4, 0x80, 0x56, 0xc8, 0xc1, 0x21, 0xbd, 0xb8,
    0xb4, 0x70, 0xc7, 0x73, 0x23, 0x4e, 0x18, 0x88, 0x7b, 0xd1, 0x16, 0x5a, 0x70, 0xc8, 0x7e, 0x65,
    0xec, 0xbd, 0xfb, 0x23, 0x27, 0xb6, 0x5e, 0xc6, 0x38, 0x0b, 0x96, 0x54, 0x50, 0xdb, 0xa3, 0xef,
    0x68, 0xf7, 0xb6, 0x72, 0x76, 0xa1, 0xa8, 0x5b, 0x20, 0x6c, 0x3a, 0xbb, 0x54, 0x3c, 0xa9, 0x23,
    0x0e, 0x67, 0x64, 0xca, 0x4f, 0xb4, 0x28, 0x37, 0x6a, 0x45, 0xaa, 0x33, 0x90, 0x5c, 0x73, 0x00,
    0xab, 0x9a, 0x2c, 0xe6, 0x28, 0x0f, 0x89, 0xf7, 0x4a, 0xf9, 0xe4, 0x6e, 0x1b, 0x43, 0xdd, 0xd7,
    0xfa, 0x1a, 0x33, 0x83, 0x35, 0x6e, 0x12, 0x5a, 0x74, 0x43, 0x33, 0xfc, 0xe2, 0xcb, 0xfb, 0xec,
    0x00, 0x00, 0x00, 0x07, 0x8c, 0xad, 0x8e, 0x98, 0x62, 0xc8, 0x0c, 0xc2, 0x68, 0x74, 0x0a, 0xd3,
    0x81, 0x7d, 0x96, 0x01, 0x37, 0x22, 0xc6, 0x26, 0xb2, 0x6a, 0x76, 0x86, 0x67, 0x2f, 0x36, 0xe2,
    0x17, 0xc9, 0xd4, 0x0d, 0x56, 0x07, 0x7f, 0xe5, 0x53, 0x05, 0x85, 0x59, 0x05, 0xec, 0x2d, 0x05,
    0x9b, 0x3c, 0xeb, 0x1a, 0xb6, 0x67, 0x20, 0x2f, 0xab, 0xad, 0x92, 0xb7, 0xc8, 0x8e, 0x90, 0x01,
    0xc9, 0xc4, 0x33, 0x9a, 0x5b, 0x66, 0xc3, 0xb0, 0x67, 0x13, 0xf7, 0xd7, 0xd3, 0x65, 0xeb, 0xca,
    0xa6, 0xab, 0x5e, 0xad, 0xba, 0x58, 0x9b, 0xda, 0xa3, 0xcc, 0xfa, 0xd4, 0x12, 0xad, 0x0b, 0x1d,
    0x1c, 0xaa, 0xc0, 0x19, 0xb2, 0x44, 0xa4, 0xd8, 0xf8, 0xdf, 0xa5, 0x5b, 0xaf, 0xaf, 0xd9, 0x54,
    0x38, 0x15, 0x49, 0xf8, 0xce, 0x0e, 0x69, 0x2e, 0xb4, 0x2a, 0xbe, 0x36, 0x48, 0x0f, 0xc3, 0x0d,
    0xc8, 0x3d, 0x49, 0xed, 0xae, 0xed, 0x90, 0x1c, 0x4c, 0x57, 0xf9, 0xfb, 0x0e, 0x9a, 0x65, 0x04,
    0xf2, 0x40, 0xad, 0xc5, 0xa0, 0x55, 0x07, 0x2d, 0xf7, 0xe2, 0x34, 0x6b, 0xf3, 0xc3, 0x99, 0x59,
    0x16, 0x5e, 0x28, 0x50, 0xd5, 0x34, 0x6f, 0x3a, 0x9d, 0x7f, 0x54, 0xd5, 0xfd, 0xe7, 0x6c, 0x00,
    0x3e, 0xdd, 0x96, 0xb9, 0x6b, 0x01, 0x84, 0x24, 0x69, 0xd9, 0xaa, 0xbd, 0x56, 0x6d, 0x8b, 0x4d,
    0x50, 0x9b, 0xbf, 0x54, 0x92, 0xc1, 0x7c, 0x05, 0xdb, 0xcb, 0x71, 0x25, 0xfb, 0xa0, 0x04, 0xbd,
    0xb8, 0xf2, 0x0b, 0x4e, 0xf4, 0x21, 0x46, 0x6c, 0x6b, 0x75, 0x1e, 0xc0, 0x91, 0xf1, 0x95, 0x1e,
    0xc9, 0x19, 0x55, 0x6b, 0xe6, 0x18, 0x45, 0xbc, 0x12, 0xb7, 0xc2, 0x6d, 0x08, 0x71, 0xb1, 0x18,
    0x50, 0xe1, 0xb4, 0xe3, 0xb9, 0x89, 0x53, 0xbb, 0x31, 0xb0, 0x6b, 0x41, 0x3e, 0xad, 0x0a, 0xd7,
    0x97, 0x84, 0x1e, 0xf5, 0x51, 0x00, 0x84, 0x3b, 0x03, 0x58, 0xf0, 0x5a, 0x12, 0xe4, 0xf2, 0x2a,
    0x1a, 0xf7, 0xe2, 0x5c, 0x7b, 0x34, 0x8e, 0x31, 0x20, 0x2d, 0x2f, 0xf3, 0x60, 0x14, 0x38, 0x7c,
    0x3b, 0x29, 0x4a, 0x4c, 0x96, 0xe4, 0x40, 0x74, 0x28, 0xf3, 0x8c, 0x0a, 0x02, 0x64, 0x17, 0xb3,
    0x9f, 0xab, 0x66, 0xf8, 0x61, 0x45, 0x78, 0x9d, 0xcb, 0x78, 0x4b, 0x95, 0x07, 0x51, 0xdd, 0x80,
    0x34, 0x46, 0x83, 0xdb, 0xb0, 0x3d, 0xdb, 0x8d, 0x1c, 0x4d, 0x5e, 0x8a, 0xbb, 0x15, 0x25, 0x79,
    0x49, 0x4a, 0xa4, 0x0f, 0x00, 0x00, 0x00, 0x01, 0x93, 0xe0, 0x2b, 0x60, 0x52, 0x71, 0x9f, 0x60,
    0x7d, 0xac, 0xd3, 0xa0, 0x88, 0x27, 0x4f, 0x65, 0x59, 0x6b, 0xd0, 0xd0, 0x99, 0x20, 0xb6, 0x1a,
    0xb5, 0xda, 0x61, 0xbb, 0xdc, 0x7f, 0x50, 0x49, 0x33, 0x4c, 0xf1, 0x12, 0x13, 0x94, 0x5d, 0x57,
    0xe5, 0xac, 0x7d, 0x05, 0x5d, 0x04, 0x2b, 0x7e, 0x02, 0x4a, 0xa2, 0xb2, 0xf0, 0x8f, 0x0a, 0x91,
    0x26, 0x08, 0x05, 0x27, 0x2d, 0xc5, 0x10, 0x51, 0xc6, 0xe4, 0x7a, 0xd4, 0xfa, 0x40, 0x3b, 0x02,
    0xb4, 0x51, 0x0b, 0x64, 0x7a, 0xe3, 0xd1, 0x77, 0x0b, 0xac, 0x03, 0x26, 0xa8, 0x05, 0xbb, 0xef,
    0xd4, 0x80, 0x56, 0xc8, 0xc1, 0x21, 0xbd, 0xb8, 0x83, 0x92, 0xdd, 0xfa, 0xab, 0x36, 0xcb, 0xb0,
    0x1e, 0xaf, 0xde, 0x83, 0xbd, 0xea, 0x87, 0x14, 0x7f, 0x96, 0xab, 0xa1, 0x73, 0x31, 0xff, 0xe6,
    0xb5, 0xe7, 0x3a, 0x84, 0x9f, 0x16, 0x2f, 0x90, 0x06, 0xd4, 0xbf, 0xa3, 0x01, 0x7a, 0x0d, 0xba,
    0x6a, 0x31, 0x2f, 0xba, 0xd8, 0x7e, 0x51, 0x83, 0x15, 0x47, 0xf4, 0x97, 0xe0, 0x42, 0x6d, 0x55,
    0x74, 0x37, 0x71, 0x1a, 0x39, 0xee, 0xef, 0x3e, 0x95, 0xe8, 0x09, 0x33, 0xfa, 0x2a, 0xf1, 0xa1,
    0x25, 0xb9, 0xa8, 0xeb, 0x9d, 0x44, 0x75, 0xd9, 0x0d, 0x52, 0x2e, 0x59, 0xfe, 0x4e, 0x1c, 0x6b,
    0xac, 0x86, 0x4b, 0x11, 0x4b, 0xc1, 0x3b, 0xbc, 0x00, 0x00, 0x00, 0x00,
];

/// fr.Hash domain separator for the per-commitment challenge (gnark `constraint.CommitmentDst`).
const COMMITMENT_DST: &[u8] = b"bsb22-commitment";
/// L from gnark `fr.Hash`: 16 + ceil(bits/8) = 16 + 32 = 48 bytes of XMD output per element.
const FR_HASH_L: usize = 48;

/// Parsed Cardano-v2 verifying key.
pub(crate) struct VerifyingKey {
    pub alpha_g1: G1Affine,
    pub beta_g2: G2Affine,
    pub gamma_g2: G2Affine,
    pub delta_g2: G2Affine,
    pub(crate) ic: Vec<G1Affine>,
    pub(crate) commitment_keys: Vec<CommitmentKey>,
    /// committed[j] = 1-indexed public-wire positions commitment j binds (empty for our circuit).
    pub(crate) committed: Vec<Vec<u32>>,
}

pub(crate) struct CommitmentKey {
    pub(crate) g: G2Affine,
    pub(crate) g_sigma_neg: G2Affine,
}

/// Parsed Cardano-v2 proof. `commitments_uncompressed[j]` is the exact 96-byte gnark hash input.
pub(crate) struct Proof {
    pub(crate) a: G1Affine,
    pub(crate) b: G2Affine,
    pub(crate) c: G1Affine,
    pub(crate) commitments: Vec<G1Affine>,
    pub(crate) commitments_uncompressed: Vec<[u8; 96]>,
    pub(crate) commitment_pok: G1Affine,
}

// ---- byte readers ----

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, i: 0 }
    }
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8]> {
        // Checked add: `i + n` must not wrap on the 32-bit zkVM target.
        let end = self.i.checked_add(n).filter(|&e| e <= self.b.len());
        let Some(end) = end else {
            bail!("truncated reading {what}");
        };
        let s = &self.b[self.i..end];
        self.i = end;
        Ok(s)
    }
    fn u32(&mut self, what: &'static str) -> Result<u32> {
        let s = self.take(4, what)?;
        Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn g1(&mut self, what: &'static str) -> Result<G1Affine> {
        let s = self.take(48, what)?;
        let mut buf = [0u8; 48];
        buf.copy_from_slice(s);
        Option::<G1Affine>::from(G1Affine::from_compressed(&buf))
            .ok_or_else(|| anyhow!("invalid G1 point: {what}"))
    }
    fn g2(&mut self, what: &'static str) -> Result<G2Affine> {
        let s = self.take(96, what)?;
        let mut buf = [0u8; 96];
        buf.copy_from_slice(s);
        Option::<G2Affine>::from(G2Affine::from_compressed(&buf))
            .ok_or_else(|| anyhow!("invalid G2 point: {what}"))
    }
    fn done(&self) -> bool {
        self.i == self.b.len()
    }
}

pub(crate) fn parse_vk(bytes: &[u8]) -> Result<VerifyingKey> {
    let mut r = Reader::new(bytes);
    let alpha_g1 = r.g1("alpha_g1")?;
    let beta_g2 = r.g2("beta_g2")?;
    let gamma_g2 = r.g2("gamma_g2")?;
    let delta_g2 = r.g2("delta_g2")?;
    // NB: counts come from the input; never pre-size from them (a hostile u32 would request a
    // multi-GB allocation). `Vec::new()` grows only as far as `take()` lets reads succeed.
    let ic_count = r.u32("ic_count")? as usize;
    let mut ic = Vec::new();
    for _ in 0..ic_count {
        ic.push(r.g1("ic")?);
    }
    let n_c = r.u32("nC")? as usize;
    let mut commitment_keys = Vec::new();
    let mut committed = Vec::new();
    for _ in 0..n_c {
        let g = r.g2("pedersen_G")?;
        let g_sigma_neg = r.g2("pedersen_GSigmaNeg")?;
        let n_idx = r.u32("committed_count")? as usize;
        let mut idxs = Vec::new();
        for _ in 0..n_idx {
            idxs.push(r.u32("committed_index")?);
        }
        commitment_keys.push(CommitmentKey { g, g_sigma_neg });
        committed.push(idxs);
    }
    if !r.done() {
        bail!("verifying key has trailing bytes");
    }
    Ok(VerifyingKey {
        alpha_g1,
        beta_g2,
        gamma_g2,
        delta_g2,
        ic,
        commitment_keys,
        committed,
    })
}

pub(crate) fn parse_proof(bytes: &[u8]) -> Result<Proof> {
    let mut r = Reader::new(bytes);
    let a = r.g1("a_g1")?;
    let b = r.g2("b_g2")?;
    let c = r.g1("c_g1")?;
    // The seal is attacker-controlled: never pre-size from `n_c` (see parse_vk).
    let n_c = r.u32("nC")? as usize;
    let mut commitments = Vec::new();
    let mut commitments_uncompressed = Vec::new();
    for _ in 0..n_c {
        let cm = r.g1("commitment")?;
        let unc = r.take(96, "commitment_uncompressed")?;
        let mut buf = [0u8; 96];
        buf.copy_from_slice(unc);
        let from_unc: Option<G1Affine> = G1Affine::from_uncompressed(&buf).into();
        match from_unc {
            Some(p) if p == cm => {}
            _ => bail!("commitment compressed/uncompressed encode different points"),
        }
        commitments.push(cm);
        commitments_uncompressed.push(buf);
    }
    let commitment_pok = r.g1("commitment_pok")?;
    if !r.done() {
        bail!("proof has trailing bytes");
    }
    Ok(Proof {
        a,
        b,
        c,
        commitments,
        commitments_uncompressed,
        commitment_pok,
    })
}

/// parse_public reads the Cardano-v2 public.bin (u32 n_inner ‖ u32 n_limbs ‖ scalars 32 B BE);
/// requires n_limbs == 1 (native BLS scalars) and returns the n_inner field elements.
pub(crate) fn parse_public(bytes: &[u8]) -> Result<Vec<Scalar>> {
    let mut r = Reader::new(bytes);
    let n_inner = r.u32("n_inner_pub")? as usize;
    let n_limbs = r.u32("n_limbs_per_scalar")?;
    if n_limbs != 1 {
        bail!("n_limbs_per_scalar = {n_limbs}, native verifier requires 1");
    }
    let mut out = Vec::new();
    for _ in 0..n_inner {
        let s = r.take(32, "public scalar")?;
        out.push(scalar_from_be(s)?);
    }
    if !r.done() {
        bail!("public.bin has trailing bytes");
    }
    Ok(out)
}

// ---- hash-to-field (gnark fr.Hash) ----

/// expand_message_xmd(SHA-256) per RFC 9380, byte-identical to gnark-crypto `hash.ExpandMsgXmd`.
fn expand_message_xmd(msg: &[u8], dst: &[u8], len_in_bytes: usize) -> Vec<u8> {
    const B_IN_BYTES: usize = 32; // SHA-256 output
    const S_IN_BYTES: usize = 64; // SHA-256 block
    let ell = len_in_bytes.div_ceil(B_IN_BYTES);
    assert!(ell <= 255 && dst.len() <= 255);
    let size_domain = dst.len() as u8;

    let mut h = Sha256::new();
    h.update([0u8; S_IN_BYTES]);
    h.update(msg);
    h.update([(len_in_bytes >> 8) as u8, len_in_bytes as u8, 0u8]);
    h.update(dst);
    h.update([size_domain]);
    let b0 = h.finalize();

    let mut h = Sha256::new();
    h.update(b0);
    h.update([1u8]);
    h.update(dst);
    h.update([size_domain]);
    let mut b_prev = h.finalize();

    let mut res = alloc::vec![0u8; len_in_bytes];
    let first = B_IN_BYTES.min(len_in_bytes);
    res[..first].copy_from_slice(&b_prev[..first]);

    for i in 2..=ell {
        let mut strxor = [0u8; B_IN_BYTES];
        for j in 0..B_IN_BYTES {
            strxor[j] = b0[j] ^ b_prev[j];
        }
        let mut h = Sha256::new();
        h.update(strxor);
        h.update([i as u8]);
        h.update(dst);
        h.update([size_domain]);
        b_prev = h.finalize();
        let start = B_IN_BYTES * (i - 1);
        let end = (B_IN_BYTES * i).min(len_in_bytes);
        res[start..end].copy_from_slice(&b_prev[..end - start]);
    }
    res
}

/// reduce a big-endian byte string mod r (gnark `SetBytes` then reduce).
fn reduce_be(bytes: &[u8]) -> Scalar {
    let two56 = Scalar::from(256u64);
    let mut acc = Scalar::zero();
    for &b in bytes {
        acc = acc * two56 + Scalar::from(b as u64);
    }
    acc
}

/// scalar_from_be parses a canonical 32-byte big-endian field element (gnark `fr.Marshal`).
fn scalar_from_be(be: &[u8]) -> Result<Scalar> {
    let mut le = [0u8; 32];
    for i in 0..32 {
        le[i] = be[31 - i];
    }
    Option::<Scalar>::from(Scalar::from_bytes(&le)).ok_or_else(|| anyhow!("public input >= r"))
}

fn fr_hash(msg: &[u8], dst: &[u8]) -> Scalar {
    reduce_be(&expand_message_xmd(msg, dst, FR_HASH_L))
}

fn scalar_to_be(s: &Scalar) -> [u8; 32] {
    let le = s.to_bytes();
    let mut be = [0u8; 32];
    for i in 0..32 {
        be[i] = le[31 - i];
    }
    be
}

/// verify checks a parsed proof against a VK and the public inputs (the risc0 5-input schema),
/// returning Ok(()) iff gnark's verification equation holds.
pub(crate) fn verify(vk: &VerifyingKey, proof: &Proof, public: &[Scalar]) -> Result<()> {
    let n_c = vk.commitment_keys.len();
    if proof.commitments.len() != n_c || vk.committed.len() != n_c {
        bail!("commitment count mismatch");
    }
    let expected_public = vk
        .ic
        .len()
        .checked_sub(1 + n_c)
        .ok_or_else(|| anyhow!("ic too small"))?;
    if public.len() != expected_public {
        bail!(
            "got {} public inputs, expected {expected_public}",
            public.len()
        );
    }

    // (2) per-commitment challenge h_j, appended to the public vector.
    let mut public_ext = public.to_vec();
    for j in 0..n_c {
        let mut prehash: Vec<u8> = Vec::new();
        prehash.extend_from_slice(&proof.commitments_uncompressed[j]);
        for &idx in &vk.committed[j] {
            let p = public
                .get((idx as usize).wrapping_sub(1))
                .ok_or_else(|| anyhow!("committed index out of range"))?;
            prehash.extend_from_slice(&scalar_to_be(p));
        }
        public_ext.push(fr_hash(&prehash, COMMITMENT_DST));
    }

    // (3) PoK pairing. nC=1 ⇒ fold = identity, challenge unused: e(C, GSigmaNeg)·e(pok, G) == 1.
    if n_c == 1 {
        let terms = [
            (
                &proof.commitments[0],
                &G2Prepared::from(vk.commitment_keys[0].g_sigma_neg),
            ),
            (
                &proof.commitment_pok,
                &G2Prepared::from(vk.commitment_keys[0].g),
            ),
        ];
        if multi_miller_loop(&terms).final_exponentiation() != Gt::identity() {
            bail!("commitment PoK check failed");
        }
    } else if n_c > 1 {
        bail!("nC>1 PoK folding not implemented (our circuit is nC=1)");
    }

    // (4) kSum = K[0] + Σ public_ext[i]·K[i+1] + Σ C_j.
    let mut k_sum = G1Projective::from(vk.ic[0]);
    for (i, s) in public_ext.iter().enumerate() {
        k_sum += G1Projective::from(vk.ic[i + 1]) * s;
    }
    for cm in &proof.commitments {
        k_sum += G1Projective::from(*cm);
    }
    let k_sum = k_sum.to_affine();

    // (5) e(A,B) · e(C,−δ) · e(kSum,−γ) == e(α,β).
    let neg_delta = G2Prepared::from(-vk.delta_g2);
    let neg_gamma = G2Prepared::from(-vk.gamma_g2);
    let b_prep = G2Prepared::from(proof.b);
    let lhs = multi_miller_loop(&[
        (&proof.a, &b_prep),
        (&proof.c, &neg_delta),
        (&k_sum, &neg_gamma),
    ])
    .final_exponentiation();
    if lhs != pairing(&vk.alpha_g1, &vk.beta_g2) {
        bail!("groth16 pairing check failed");
    }
    Ok(())
}

/// verify_cardano parses the Cardano-v2 vk/proof/public byte blobs and verifies.
pub fn verify_cardano(vk_bytes: &[u8], proof_bytes: &[u8], public_bytes: &[u8]) -> Result<()> {
    let vk = parse_vk(vk_bytes)?;
    let proof = parse_proof(proof_bytes)?;
    let public = parse_public(public_bytes)?;
    verify(&vk, &proof, &public)
}

/// verify_seal verifies a Cardano-v2 vk + proof against public inputs supplied as canonical 32-byte
/// big-endian field elements (the risc0 5-input schema, recomputed from the receipt claim). This is
/// the entry point the `Groth16Bls` receipt's `verify_integrity` uses.
pub fn verify_seal(vk_bytes: &[u8], proof_bytes: &[u8], public_be: &[[u8; 32]]) -> Result<()> {
    let vk = parse_vk(vk_bytes)?;
    let proof = parse_proof(proof_bytes)?;
    let mut public = Vec::with_capacity(public_be.len());
    for be in public_be {
        public.push(scalar_from_be(be)?);
    }
    verify(&vk, &proof, &public)
}

/// digest_be returns the big-endian bytes of a risc0 [Digest] (whose `as_bytes` is little-endian),
/// matching gnark's `split_digest`/control-id reversal.
fn digest_be(d: &R0Digest) -> [u8; 32] {
    let le = d.as_bytes();
    let mut be = [0u8; 32];
    for i in 0..32 {
        be[i] = le[31 - i];
    }
    be
}

/// split_digest_be splits a digest into (low, high) 16-byte halves, each as a 32-byte big-endian
/// field element — gnark `split_digest`: low = be[16..32], high = be[0..16].
fn split_digest_be(d: &R0Digest) -> ([u8; 32], [u8; 32]) {
    let be = digest_be(d);
    let mut lo = [0u8; 32];
    let mut hi = [0u8; 32];
    lo[16..].copy_from_slice(&be[16..32]);
    hi[16..].copy_from_slice(&be[0..16]);
    (lo, hi)
}

/// verify_bls_receipt verifies a `Groth16Bls` receipt seal (Cardano-v2 proof bytes) by recomputing
/// the 5 public inputs from the claim the RISC0 way — [control_root_lo, control_root_hi,
/// claim_digest_lo, claim_digest_hi, control_id] — then checking the pairing equation. The control
/// id is the digest read as a (big-endian here) field element, matching the BN254 `Verifier`.
pub fn verify_bls_receipt(
    proof_seal: &[u8],
    control_root: &R0Digest,
    claim_digest: &R0Digest,
    control_id: &R0Digest,
    vk_bytes: &[u8],
) -> Result<()> {
    let (cr_lo, cr_hi) = split_digest_be(control_root);
    let (cl_lo, cl_hi) = split_digest_be(claim_digest);
    let cid = digest_be(control_id);
    verify_seal(vk_bytes, proof_seal, &[cr_lo, cr_hi, cl_lo, cl_hi, cid])
}

#[cfg(test)]
mod tests {
    use super::*;

    // Fixtures: `groth16bls prove` run on the committed `identity_bls` seal. The hardcoded
    // control_root / claim_digest / control_id constants in the tests below are the authoritative
    // values for that seal's source receipt (ALLOWED_CONTROL_ROOT, the ReceiptClaim digest, and
    // BLS_IDENTITY_CONTROL_ID) — so these tests are self-contained KATs, not dependent on any
    // external artifact.
    const VK: &[u8] = include_bytes!("../testdata/bls/vk.cardano.bin");
    const PROOF: &[u8] = include_bytes!("../testdata/bls/proof.cardano.bin");
    const PUBLIC: &[u8] = include_bytes!("../testdata/bls/public.cardano.bin");

    #[test]
    fn accepts_real_proof() {
        verify_cardano(VK, PROOF, PUBLIC).expect("real gnark proof must verify");
    }

    #[test]
    fn rejects_tampered_proof() {
        let mut bad = PROOF.to_vec();
        bad[80] ^= 0x01;
        assert!(verify_cardano(VK, &bad, PUBLIC).is_err());
    }

    #[test]
    fn rejects_wrong_public() {
        let vk = parse_vk(VK).unwrap();
        let proof = parse_proof(PROOF).unwrap();
        let mut public = parse_public(PUBLIC).unwrap();
        public[0] += Scalar::from(1u64);
        assert!(verify(&vk, &proof, &public).is_err());
    }

    // Non-circular cross-check: the real proof's public inputs must equal the receipt-derived
    // values `verify_bls_receipt` computes from the RISC0 constants — confirming the gnark prover
    // and the Rust split agree on byte-order. (Values are the upstream ALLOWED_CONTROL_ROOT and
    // BLS_IDENTITY_CONTROL_ID; duplicated here to avoid depending on risc0-circuit-recursion.)
    #[test]
    fn split_matches_real_proof_publics() {
        let control_root =
            risc0_zkp::digest!("a54dc85ac99f851c92d7c96d7318af41dbe7c0194edfcc37eb4d422a998c1f56");
        let control_id =
            risc0_zkp::digest!("5b53e73e4d7c7a440567053460d07f582c62b6b9dafd1cb6e116092068409368");
        let public = parse_public(PUBLIC).unwrap(); // [cr_lo, cr_hi, cl_lo, cl_hi, cid]

        // Authoritative claim digest of the source receipt for the committed proof (the printed
        // KAT from the fixture-dump; same value pinned in go/stark/claim_test.go).
        let claim_digest =
            risc0_zkp::digest!("ebab934ddc79d3601d84192a471489b1dbc920753cc2a805fa274c801e4bf838");

        let (cr_lo, cr_hi) = split_digest_be(&control_root);
        assert_eq!(
            public[0],
            scalar_from_be(&cr_lo).unwrap(),
            "control_root low half"
        );
        assert_eq!(
            public[1],
            scalar_from_be(&cr_hi).unwrap(),
            "control_root high half"
        );
        let (cl_lo, cl_hi) = split_digest_be(&claim_digest);
        assert_eq!(
            public[2],
            scalar_from_be(&cl_lo).unwrap(),
            "claim_digest low half"
        );
        assert_eq!(
            public[3],
            scalar_from_be(&cl_hi).unwrap(),
            "claim_digest high half"
        );
        assert_eq!(
            public[4],
            scalar_from_be(&digest_be(&control_id)).unwrap(),
            "control_id"
        );
    }

    // End-to-end receipt verify: exactly what Groth16Receipt::verify_integrity_bls_with_context runs
    // — recompute all 5 publics from the claim + control constants, then check the pairing. This is
    // the strongest seam test: it binds the committed proof to the source receipt's real claim.
    #[test]
    fn verify_bls_receipt_accepts_real() {
        let control_root =
            risc0_zkp::digest!("a54dc85ac99f851c92d7c96d7318af41dbe7c0194edfcc37eb4d422a998c1f56");
        let claim_digest =
            risc0_zkp::digest!("ebab934ddc79d3601d84192a471489b1dbc920753cc2a805fa274c801e4bf838");
        let control_id =
            risc0_zkp::digest!("5b53e73e4d7c7a440567053460d07f582c62b6b9dafd1cb6e116092068409368");
        verify_bls_receipt(PROOF, &control_root, &claim_digest, &control_id, VK)
            .expect("real receipt must verify against its source claim");
    }

    // ADVERSARIAL: no single-byte mutation, truncation, or extension of the proof seal may verify
    // (malleability) or panic (DoS). The seal is fully attacker-controlled.
    #[test]
    fn verify_bls_receipt_rejects_all_proof_mutations() {
        let control_root =
            risc0_zkp::digest!("a54dc85ac99f851c92d7c96d7318af41dbe7c0194edfcc37eb4d422a998c1f56");
        let claim_digest =
            risc0_zkp::digest!("ebab934ddc79d3601d84192a471489b1dbc920753cc2a805fa274c801e4bf838");
        let control_id =
            risc0_zkp::digest!("5b53e73e4d7c7a440567053460d07f582c62b6b9dafd1cb6e116092068409368");
        let check = |seal: &[u8]| {
            // catch_unwind proves no hostile seal panics (DoS); the result must be Err (no forge).
            std::panic::catch_unwind(|| {
                verify_bls_receipt(seal, &control_root, &claim_digest, &control_id, VK)
            })
            .expect("verifier must not panic on a hostile seal")
        };
        // Sanity: the unmutated seal verifies.
        check(PROOF).expect("baseline must verify");
        // Every byte × {0x01,0x80,0xff} flip must reject.
        for i in 0..PROOF.len() {
            for x in [0x01u8, 0x80, 0xff] {
                let mut m = PROOF.to_vec();
                m[i] ^= x;
                assert!(check(&m).is_err(), "mutation at byte {i} ^ {x:#x} verified!");
            }
        }
        // Truncations and an extension must reject.
        for len in 0..PROOF.len() {
            assert!(check(&PROOF[..len]).is_err(), "truncation to {len} verified!");
        }
        let mut extended = PROOF.to_vec();
        extended.push(0);
        assert!(check(&extended).is_err(), "trailing-byte seal verified!");
    }

    // A wrong claim digest must be rejected (the claim binding is real, not vacuous).
    #[test]
    fn verify_bls_receipt_rejects_wrong_claim() {
        let control_root =
            risc0_zkp::digest!("a54dc85ac99f851c92d7c96d7318af41dbe7c0194edfcc37eb4d422a998c1f56");
        let wrong_claim =
            risc0_zkp::digest!("0000000000000000000000000000000000000000000000000000000000000001");
        let control_id =
            risc0_zkp::digest!("5b53e73e4d7c7a440567053460d07f582c62b6b9dafd1cb6e116092068409368");
        assert!(verify_bls_receipt(PROOF, &control_root, &wrong_claim, &control_id, VK).is_err());
    }
}
