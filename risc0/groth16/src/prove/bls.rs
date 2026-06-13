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

//! BLS12-381 Groth16 prover for the `identity_bls` path. It is the gnark analogue of the BN254
//! `shrink_wrap` (docker/cuda): it shells out to the standalone `groth16bls` Go binary — the BLS
//! equivalent of rapidsnark — passing the `identity_bls` seal and reading back the proof.
//!
//! The Go binary is differently compiled (Go + optional ICICLE/CUDA), so it is installed
//! separately (rzup-style) rather than vendored. Its location resolves as:
//!   `$RISC0_GROTH16_BLS_BIN` (full path) → `groth16bls` on `$PATH`.
//! Keys (ccs/pk/vk) resolve inside the binary via its own `$RISC0_GROTH16_BLS_HOME` / default.

use std::process::Command;

use anyhow::{bail, Context, Result};
use tempfile::tempdir;

/// Output of the BLS Groth16 prover: the Cardano-v2 proof bytes (the receipt seal), the Cardano-v2
/// public-input bytes, and the Cardano-v2 verifying-key bytes (the key the proof was ACTUALLY made
/// with — the receipt's `verifier_parameters` is bound to its digest, so a verifier configured with
/// a different key fails closed).
pub struct BlsShrinkWrap {
    /// Cardano-v2 proof bytes (a_g1 ‖ b_g2 ‖ c_g1 ‖ nC ‖ commitment(dual) ‖ pok). The receipt seal.
    pub proof: Vec<u8>,
    /// Cardano-v2 public bytes (u32 n_inner ‖ u32 n_limbs ‖ 5×32 B). Recomputable from the claim.
    pub public: Vec<u8>,
    /// Cardano-v2 verifying-key bytes of the key the prover used (from its keys dir).
    pub vk: Vec<u8>,
}

/// CPU build of the Go prover (always the fallback).
const BLS_BIN_CPU: &str = "groth16bls";
/// GPU (ICICLE) build of the Go prover, preferred when compiled with the `cuda` feature.
#[cfg(feature = "cuda")]
const BLS_BIN_GPU: &str = "groth16bls-gpu";

/// preferred_bin picks the binary: `$RISC0_GROTH16_BLS_BIN` overrides everything; otherwise the
/// GPU build under the `cuda` feature, else the CPU build. RISC0 thus selects GPU/CPU by its own
/// CUDA feature, mirroring the BN254 `shrink_wrap` cuda/docker split.
fn preferred_bin() -> String {
    if let Ok(p) = std::env::var("RISC0_GROTH16_BLS_BIN") {
        return p;
    }
    #[cfg(feature = "cuda")]
    {
        return BLS_BIN_GPU.to_string();
    }
    #[cfg(not(feature = "cuda"))]
    {
        BLS_BIN_CPU.to_string()
    }
}

/// shrink_wrap_bls Groth16-proves an `identity_bls` seal via the `groth16bls` Go binary. `dev`
/// passes `--dev` (allowing INSECURE dev keys); a non-dev call REFUSES — inside the Go binary,
/// before the costly prove — if only dev / no ceremony keys are present.
///
/// If the preferred (e.g. GPU) binary is not installed, it falls back to the CPU build.
pub fn shrink_wrap_bls(identity_bls_seal_bytes: &[u8], dev: bool) -> Result<BlsShrinkWrap> {
    let bin = preferred_bin();
    match run_prover(&bin, identity_bls_seal_bytes, dev) {
        Err(e) if is_not_found(&e) && bin != BLS_BIN_CPU => {
            tracing::warn!("{bin} not found, falling back to CPU prover {BLS_BIN_CPU}");
            run_prover(BLS_BIN_CPU, identity_bls_seal_bytes, dev)
        }
        other => other,
    }
}

fn is_not_found(e: &anyhow::Error) -> bool {
    e.downcast_ref::<std::io::Error>()
        .map(|io| io.kind() == std::io::ErrorKind::NotFound)
        .unwrap_or(false)
}

fn run_prover(bin: &str, identity_bls_seal_bytes: &[u8], dev: bool) -> Result<BlsShrinkWrap> {
    // A unique scratch dir per invocation (under $RISC0_WORK_DIR if set, for debug visibility) so
    // concurrent or stale runs can never cross-read each other's seal.bin / proof.cardano.bin.
    let tmp_dir = match std::env::var_os("RISC0_WORK_DIR") {
        Some(root) => tempfile::tempdir_in(root)?,
        None => tempdir()?,
    };
    let work_dir = tmp_dir.path();

    let seal_path = work_dir.join("seal.bin");
    std::fs::write(&seal_path, identity_bls_seal_bytes)?;

    tracing::debug!("running {bin} prove");
    let mut cmd = Command::new(bin);
    cmd.arg("prove")
        .arg("--seal")
        .arg(&seal_path)
        .arg("--out")
        .arg(work_dir);
    if dev {
        cmd.arg("--dev");
    }
    // Preserve the raw io::Error (so a NotFound can trigger the CPU fallback in shrink_wrap_bls).
    let output = cmd.output().map_err(anyhow::Error::new)?;
    if !output.status.success() {
        bail!(
            "{bin} prove failed (exit {:?}): {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let proof = std::fs::read(work_dir.join("proof.cardano.bin"))
        .context("reading proof.cardano.bin from the BLS prover")?;
    let public = std::fs::read(work_dir.join("public.cardano.bin"))
        .context("reading public.cardano.bin from the BLS prover")?;
    let vk = std::fs::read(work_dir.join("vk.cardano.bin"))
        .context("reading vk.cardano.bin from the BLS prover")?;
    Ok(BlsShrinkWrap { proof, public, vk })
}
