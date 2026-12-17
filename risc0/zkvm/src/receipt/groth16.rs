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

use alloc::vec::Vec;

use anyhow::Result;
use borsh::{BorshDeserialize, BorshSerialize};
use derive_more::Debug;
use risc0_binfmt::{tagged_struct, Digestible};
use risc0_circuit_recursion::control_id::{
    ALLOWED_CONTROL_ROOT, BLS_IDENTITY_CONTROL_ID, BN254_IDENTITY_CONTROL_ID,
};
use risc0_groth16::{Verifier, VerifyingKey};
use risc0_zkp::core::hash::sha::Sha256;
use risc0_zkp::{core::digest::Digest, verify::VerificationError};
use serde::{Deserialize, Serialize};

// Make succinct receipt available through this `receipt` module.
use crate::{
    claim::Unknown,
    receipt::{succinct::allowed_control_root, VerifierContext},
    sha, MaybePruned,
};

/// A receipt composed of a Groth16 over the BN_254 curve
#[derive(Clone, Debug, Deserialize, Serialize, BorshSerialize, BorshDeserialize)]
#[cfg_attr(test, derive(PartialEq))]
#[non_exhaustive]
pub struct Groth16Receipt<Claim> {
    /// A Groth16 proof of a zkVM execution with the associated claim.
    #[debug("{} bytes", seal.len())]
    pub seal: Vec<u8>,

    /// [ReceiptClaim][crate::ReceiptClaim] containing information about the execution that this
    /// receipt proves.
    pub claim: MaybePruned<Claim>,

    /// A digest of the verifier parameters that can be used to verify this receipt.
    ///
    /// Acts as a fingerprint to identity differing proof system or circuit versions between a
    /// prover and a verifier. Is not intended to contain the full verifier parameters, which must
    /// be provided by a trusted source (e.g. packaged with the verifier code).
    pub verifier_parameters: Digest,
}

impl<Claim> Groth16Receipt<Claim> {
    /// Create a [Groth16Receipt] from the given seal, claim, and verifier parameters digest.
    pub fn new(seal: Vec<u8>, claim: MaybePruned<Claim>, verifier_parameters: Digest) -> Self {
        Self {
            seal,
            claim,
            verifier_parameters,
        }
    }

    /// Verify the integrity of this receipt, ensuring the claim is attested
    /// to by the seal.
    pub fn verify_integrity(&self) -> Result<(), VerificationError>
    where
        Claim: Digestible + core::fmt::Debug,
    {
        self.verify_integrity_with_context(&VerifierContext::default())
    }

    /// Verify the integrity of this receipt, ensuring the claim is attested
    /// to by the seal.
    pub fn verify_integrity_with_context(
        &self,
        ctx: &VerifierContext,
    ) -> Result<(), VerificationError>
    where
        Claim: Digestible + core::fmt::Debug,
    {
        let params = ctx
            .groth16_verifier_parameters
            .as_ref()
            .ok_or(VerificationError::VerifierParametersMissing)?;

        if params.digest::<sha::Impl>() != self.verifier_parameters {
            return Err(VerificationError::VerifierParametersMismatch {
                expected: params.digest::<sha::Impl>(),
                received: self.verifier_parameters,
            });
        }

        Verifier::new(
            &self.seal,
            params.control_root,
            self.claim.digest::<sha::Impl>(),
            params.bn254_control_id,
            &params.verifying_key,
        )
        .map_err(|_| VerificationError::ReceiptFormatError)?
        .verify()
        .map_err(|_| VerificationError::InvalidProof)?;

        // Everything passed
        Ok(())
    }

    /// Verify the integrity of this receipt as a BLS12-381 Groth16 (`identity_bls`) receipt: the
    /// seal is the portable proof bytes, and the 5 public inputs are recomputed from the claim
    /// (control_root / claim_digest splits + the BLS identity control id), then checked with the
    /// native `risc0_groth16::verify_bls` verifier.
    ///
    /// The BLS12-381 verifier is only compiled in with the `bls` feature. Without it, this always
    /// fails with [VerificationError::ReceiptFormatError] (fail closed).
    pub fn verify_integrity_bls_with_context(
        &self,
        ctx: &VerifierContext,
    ) -> Result<(), VerificationError>
    where
        Claim: Digestible + core::fmt::Debug,
    {
        let params = ctx
            .groth16_bls_verifier_parameters
            .as_ref()
            .ok_or(VerificationError::VerifierParametersMissing)?;

        if params.digest::<sha::Impl>() != self.verifier_parameters {
            return Err(VerificationError::VerifierParametersMismatch {
                expected: params.digest::<sha::Impl>(),
                received: self.verifier_parameters,
            });
        }

        #[cfg(feature = "bls")]
        {
            risc0_groth16::verify_bls::verify_bls_receipt(
                &self.seal,
                &params.control_root,
                &self.claim.digest::<sha::Impl>(),
                &params.bls_control_id,
                &params.verifying_key,
            )
            .map_err(|_| VerificationError::InvalidProof)?;

            Ok(())
        }

        #[cfg(not(feature = "bls"))]
        {
            tracing::warn!(
                "cannot verify a Groth16Bls receipt: risc0-zkvm was built without the `bls` feature"
            );
            Err(VerificationError::ReceiptFormatError)
        }
    }

    /// Prunes the claim, retaining its digest, and converts into a [Groth16Receipt] with an unknown
    /// claim type. Can be used to get receipts of a uniform type across heterogeneous claims.
    pub fn into_unknown(self) -> Groth16Receipt<Unknown>
    where
        Claim: Digestible,
    {
        Groth16Receipt {
            claim: MaybePruned::Pruned(self.claim.digest::<sha::Impl>()),
            seal: self.seal,
            verifier_parameters: self.verifier_parameters,
        }
    }

    /// Number of bytes used by the seal for this receipt.
    pub fn seal_size(&self) -> usize {
        core::mem::size_of_val(self.seal.as_slice())
    }
}

/// Verifier parameters used to verify a [Groth16Receipt].
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Groth16ReceiptVerifierParameters {
    /// Control root with which the receipt is expected to verify.
    pub control_root: Digest,
    /// Control ID, calculated with Poseidon over BN254 scalar field, with which the receipt is
    /// expected to verify.
    pub bn254_control_id: Digest,
    /// Groth16 verifying key with which the receipt is expected to verify.
    pub verifying_key: VerifyingKey,
}

impl Groth16ReceiptVerifierParameters {
    /// Construct verifier parameters that will accept receipts with control any of the default
    /// control ID associated with cycle counts as powers of two (po2) up to the given max
    /// inclusive.
    #[stability::unstable]
    pub fn from_max_po2(po2_max: usize) -> Self {
        Self {
            control_root: allowed_control_root("poseidon2", po2_max).unwrap(),
            bn254_control_id: BN254_IDENTITY_CONTROL_ID,
            verifying_key: risc0_groth16::verifying_key(),
        }
    }

    /// Construct verifier parameters that will accept receipts with control any of the default
    /// control ID associated with cycle counts of all supported powers of two (po2).
    #[stability::unstable]
    pub fn all_po2s() -> Self {
        Self::from_max_po2(risc0_zkp::MAX_CYCLES_PO2)
    }
}

impl Digestible for Groth16ReceiptVerifierParameters {
    /// Hash the [Groth16ReceiptVerifierParameters] to get a digest of the struct.
    fn digest<S: Sha256>(&self) -> Digest {
        tagged_struct::<S>(
            "risc0.Groth16ReceiptVerifierParameters",
            &[
                self.control_root,
                self.bn254_control_id,
                self.verifying_key.digest::<S>(),
            ],
            &[],
        )
    }
}

impl Default for Groth16ReceiptVerifierParameters {
    /// Default set of parameters used to verify a [Groth16Receipt].
    fn default() -> Self {
        Self {
            control_root: ALLOWED_CONTROL_ROOT,
            bn254_control_id: BN254_IDENTITY_CONTROL_ID,
            verifying_key: risc0_groth16::verifying_key(),
        }
    }
}

/// Verifier parameters used to verify a BLS12-381 Groth16 (`identity_bls`) receipt.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Groth16BlsReceiptVerifierParameters {
    /// Control root with which the receipt is expected to verify.
    pub control_root: Digest,
    /// Control ID, calculated with Poseidon over the BLS12-381 scalar field, with which the receipt
    /// is expected to verify.
    pub bls_control_id: Digest,
    /// BLS12-381 Groth16 verifying key (portable bytes) with which the receipt is expected to
    /// verify.
    #[debug("{} bytes", verifying_key.len())]
    pub verifying_key: Vec<u8>,
}

impl Groth16BlsReceiptVerifierParameters {
    /// Construct parameters for the default `identity_bls` control root + control id, bound to the
    /// given BLS12-381 verifying key (portable bytes). The prover stamps the receipt with the
    /// digest of THIS key, so a relying party that configures a different key fails closed.
    ///
    /// There is intentionally no `Default`: pre-ceremony there is no trusted BLS verifying key, so a
    /// verifier must obtain the correct key from a trusted source (the ceremony, packaged with the
    /// verifier) and install it via [VerifierContext::with_groth16_bls_verifier_parameters]. For dev
    /// integration the explicit, clearly-insecure `risc0_groth16::verify_bls::DEV_VERIFYING_KEY`
    /// (`bls` feature) may be passed here.
    pub fn with_verifying_key(verifying_key: Vec<u8>) -> Self {
        Self {
            control_root: ALLOWED_CONTROL_ROOT,
            bls_control_id: BLS_IDENTITY_CONTROL_ID,
            verifying_key,
        }
    }
}

impl Digestible for Groth16BlsReceiptVerifierParameters {
    /// Hash the [Groth16BlsReceiptVerifierParameters] to get a digest of the struct.
    fn digest<S: Sha256>(&self) -> Digest {
        tagged_struct::<S>(
            "risc0.Groth16BlsReceiptVerifierParameters",
            &[
                self.control_root,
                self.bls_control_id,
                *S::hash_bytes(&self.verifying_key),
            ],
            &[],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::Groth16ReceiptVerifierParameters;
    use crate::sha::Digestible;
    use risc0_zkp::core::digest::digest;

    // Check that the verifier parameters has a stable digest (and therefore a stable value). This
    // struct encodes parameters used in verification, and so this value should be updated if and
    // only if a change to the verifier parameters is expected. Updating the verifier parameters
    // will result in incompatibility with previous versions.
    #[test]
    fn groth16_receipt_verifier_parameters_is_stable() {
        assert_eq!(
            Groth16ReceiptVerifierParameters::default().digest(),
            digest!("2f34b762b3b9a25873f167d89564d1ca82713587e94cb63d6b6da047a903e605")
        );
    }

    // Pin the digest of the BLS params over the (INSECURE, fixed) dev verifying key. This detects an
    // accidental change to the dev VK bytes or the tagged-struct encoding, and must be consciously
    // updated when the dev key is replaced or when ALLOWED_CONTROL_ROOT / BLS_IDENTITY_CONTROL_ID
    // change (both are part of the digest). Needs the `bls` feature for the dev key bytes.
    #[cfg(feature = "bls")]
    #[test]
    fn groth16_bls_receipt_verifier_parameters_is_stable() {
        let params = super::Groth16BlsReceiptVerifierParameters::with_verifying_key(
            risc0_groth16::verify_bls::DEV_VERIFYING_KEY.to_vec(),
        );
        assert_eq!(
            params.digest(),
            digest!("ac6ad6455910d0eab800c69d900a0aa9be48fde8dbc5b5364b3c154e817808da")
        );
    }

    // Without the `bls` feature the BLS12-381 verifier is not compiled in, so a Groth16Bls receipt
    // must fail closed even when its verifier parameters match the installed ones.
    #[cfg(not(feature = "bls"))]
    #[test]
    fn groth16_bls_receipt_fails_closed_without_bls_feature() {
        use super::{Groth16BlsReceiptVerifierParameters, Groth16Receipt};
        use crate::{MaybePruned, Unknown, VerifierContext};
        use risc0_zkp::{core::digest::Digest, verify::VerificationError};

        let params = Groth16BlsReceiptVerifierParameters::with_verifying_key(vec![1, 2, 3]);
        let receipt = Groth16Receipt::<Unknown>::new(
            vec![],
            MaybePruned::Pruned(Digest::ZERO),
            params.digest(),
        );
        let ctx = VerifierContext::empty().with_groth16_bls_verifier_parameters(params);
        assert_eq!(
            receipt.verify_integrity_bls_with_context(&ctx),
            Err(VerificationError::ReceiptFormatError)
        );
    }

    // With the `bls` feature, the fixed known-answer proof (a copy of risc0-groth16's
    // `testdata/bls/proof.portable.bin`; risc0 v3.2.0, gnark v0.16.5 dev setup) verifies through
    // the zkvm receipt path with the default parameters, i.e. this crate's ALLOWED_CONTROL_ROOT and
    // BLS_IDENTITY_CONTROL_ID plus the dev key. A different claim digest is rejected, and so is the
    // proof under another control root or control id (here those of risc0 v3.1.0).
    #[cfg(feature = "bls")]
    #[test]
    fn groth16_bls_receipt_verifies_fixed_proof() {
        use super::{Groth16BlsReceiptVerifierParameters, Groth16Receipt};
        use crate::{MaybePruned, Unknown, VerifierContext};
        use risc0_zkp::{core::digest::Digest, verify::VerificationError};

        const PROOF: &[u8] = include_bytes!("testdata/bls/proof.portable.bin");
        let params = Groth16BlsReceiptVerifierParameters::with_verifying_key(
            risc0_groth16::verify_bls::DEV_VERIFYING_KEY.to_vec(),
        );
        // Claim digest of the source receipt (an identity_bls receipt, risc0 v3.2.0).
        let claim_digest =
            digest!("f954a01f8b13c8941496294a2f8efff01b4b37a70c0766f436d7d353af0213f7");
        let ctx = VerifierContext::empty().with_groth16_bls_verifier_parameters(params.clone());

        let receipt = Groth16Receipt::<Unknown>::new(
            PROOF.to_vec(),
            MaybePruned::Pruned(claim_digest),
            params.digest(),
        );
        receipt
            .verify_integrity_bls_with_context(&ctx)
            .expect("fixed proof must verify against the claim it was produced for");

        let wrong_claim = Groth16Receipt::<Unknown>::new(
            PROOF.to_vec(),
            MaybePruned::Pruned(Digest::ZERO),
            params.digest(),
        );
        assert_eq!(
            wrong_claim.verify_integrity_bls_with_context(&ctx),
            Err(VerificationError::InvalidProof)
        );

        let other_root = Groth16BlsReceiptVerifierParameters {
            control_root: digest!(
                "e6feef13db7aed4a731c7b0852de1f5c89b137726073f625d05333184d3a551d"
            ),
            ..params.clone()
        };
        let other_id = Groth16BlsReceiptVerifierParameters {
            bls_control_id: digest!(
                "acb4279b0e36f4c80040b8f019ebf13b751b6afeede44e5d320dbd3811e8070d"
            ),
            ..params
        };
        for other in [other_root, other_id] {
            let receipt = Groth16Receipt::<Unknown>::new(
                PROOF.to_vec(),
                MaybePruned::Pruned(claim_digest),
                other.digest(),
            );
            let ctx = VerifierContext::empty().with_groth16_bls_verifier_parameters(other);
            assert_eq!(
                receipt.verify_integrity_bls_with_context(&ctx),
                Err(VerificationError::InvalidProof)
            );
        }
    }
}
