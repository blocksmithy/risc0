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

// CUDA kernel for Poseidon over the BLS12-381 scalar field (`poseidon_bls`), the GPU
// analogue of the CPU permutation in
//   risc0/zkp/src/core/hash/poseidon_bls/mod.rs (poseidon_mix).
//
// Unlike the heavily optimized poseidon254 kernel (sparse-MDS partial-round
// factorization, folded round constants), this is a direct, *naive* port of the
// canonical permutation: for every round we add the round constants, apply the x^5
// S-box (all cells on full rounds, cell 0 only on partial rounds), then multiply by
// the full 3x3 MDS. It uses the canonical (unoptimized) round constants / MDS from
// `poseidon_bls_constants.cuh` verbatim, so it is byte-for-byte faithful to the CPU
// reference and to the seal the Go/Rust verifiers accept. Poseidon hashing is not the
// recursion prover's bottleneck (NTT / eval_check dominate), so the sparse-MDS
// optimization is intentionally omitted in favor of an obviously-correct implementation.
//
// The row/column ingestion (base-p packing of 8 BabyBear limbs per cell, the two-cell
// rate, the carried capacity cell, and the rows/fold loop structure) mirrors
// poseidon254.cuh exactly, which in turn matches the generic CPU HAL hash_rows/hash_fold
// (column-major gather -> hash_elem_slice; hash_pair). Helpers are suffixed `_bls` so
// this header can be included in the same translation unit as poseidon254.cuh without
// ODR clashes.

#include "poseidon_bls_constants.cuh"

// Reconstruct a field element from 8 BabyBear (p = 15*2^27 + 1) limbs held in `val`,
// i.e. sum_k val[k] * p^k, leaving the result in Montgomery form. Verbatim copy of
// poseidon254.cuh's add_bb31_digit / bb31_to_mont_t, renamed to avoid ODR conflicts.
template <int N, typename fr_t>
__device__ void add_bb31_digit_bls(fr_t& val, uint32_t digit) {
  static_assert(N < (sizeof(fr_t) / sizeof(uint32_t)));

  if (N == 0) {
    val[0] = digit;
    return;
  }

  union { uint32_t u[2]; uint64_t ul; } temp[N ? N : 1];
  const uint64_t mod = 0x78000001;

  for (int i = 0; i < N; i++)
    temp[i].ul = val[i] * mod;

  asm("add.cc.u32      %0, %1, %2;" : "=r"(val[0]) : "r"(temp[0].u[0]), "r"(digit));
  for (int i = 1; i < N; i++)
    asm("addc.cc.u32 %0, %1, %2;" : "=r"(val[i]) : "r"(temp[i].u[0]), "r"(temp[i - 1].u[1]));
  asm("addc.u32        %0, %1, 0;" : "=r"(val[N]) : "r"(temp[N - 1].u[1]));
}

template <typename fr_t>
__device__ __noinline__ fr_t bb31_to_mont_bls(fr_t in) {
  static_assert(sizeof(fr_t) == 32);
  fr_t out;

  add_bb31_digit_bls<0>(out, in[7]);
  add_bb31_digit_bls<1>(out, in[6]);
  add_bb31_digit_bls<2>(out, in[5]);
  add_bb31_digit_bls<3>(out, in[4]);
  add_bb31_digit_bls<4>(out, in[3]);
  add_bb31_digit_bls<5>(out, in[2]);
  add_bb31_digit_bls<6>(out, in[1]);
  add_bb31_digit_bls<7>(out, in[0]);

  out.to();
  return out;
}

template <typename fr_t>
__device__ __noinline__ fr_t to_mont_bls(fr_t fr) {
  fr.to();
  return fr;
}

// Load a canonical (non-Montgomery) constant from poseidon_bls_constants.cuh and
// convert it to Montgomery form using sppark's own field code (fr_t::to()). This is
// why the constants file carries no hand-derived Montgomery encoding.
template <typename fr_t>
__device__ __forceinline__ fr_t load_canonical_bls(const uint32_t limbs[8]) {
  fr_t v;
#pragma unroll
  for (int z = 0; z < 8; z++)
    v[z] = limbs[z];
  v.to();
  return v;
}

// x^5 S-box (alpha = 5), matching mod.rs `sbox`.
template <typename fr_t>
__device__ __forceinline__ static fr_t sbox_bls(fr_t x) {
  fr_t x2 = x * x;
  fr_t x4 = x2 * x2;
  return x4 * x;
}

// state <- MDS * state, full 3x3 multiply (row-major mds[i][j]), matching
// mod.rs `multiply_by_mds`.
template <typename fr_t>
__device__ __forceinline__ static void mds_multiply_bls(fr_t state[CELLS_BLS],
                                                        const fr_t mds[CELLS_BLS][CELLS_BLS]) {
  fr_t out[CELLS_BLS];
#pragma unroll
  for (uint32_t i = 0; i < CELLS_BLS; i++) {
    fr_t tot = mds[i][0] * state[0];
#pragma unroll
    for (uint32_t j = 1; j < CELLS_BLS; j++)
      tot += mds[i][j] * state[j];
    out[i] = tot;
  }
#pragma unroll
  for (uint32_t i = 0; i < CELLS_BLS; i++)
    state[i] = out[i];
}

// The full permutation: ROUNDS_HALF_FULL full rounds, ROUNDS_PARTIAL partial rounds,
// ROUNDS_HALF_FULL full rounds. Mirrors mod.rs `poseidon_mix` exactly, including the
// round-constant index `round*CELLS + i`.
template <typename fr_t>
__device__ __forceinline__ static void poseidon_bls_mix(fr_t state[CELLS_BLS],
                                                        const fr_t* rc,
                                                        const fr_t mds[CELLS_BLS][CELLS_BLS]) {
  uint32_t round = 0;

  for (uint32_t r = 0; r < ROUNDS_HALF_FULL_BLS; r++, round++) {
#pragma unroll
    for (uint32_t i = 0; i < CELLS_BLS; i++)
      state[i] += rc[round * CELLS_BLS + i];
#pragma unroll
    for (uint32_t i = 0; i < CELLS_BLS; i++)
      state[i] = sbox_bls(state[i]);
    mds_multiply_bls(state, mds);
  }

  for (uint32_t r = 0; r < ROUNDS_PARTIAL_BLS; r++, round++) {
#pragma unroll
    for (uint32_t i = 0; i < CELLS_BLS; i++)
      state[i] += rc[round * CELLS_BLS + i];
    state[0] = sbox_bls(state[0]);
    mds_multiply_bls(state, mds);
  }

  for (uint32_t r = 0; r < ROUNDS_HALF_FULL_BLS; r++, round++) {
#pragma unroll
    for (uint32_t i = 0; i < CELLS_BLS; i++)
      state[i] += rc[round * CELLS_BLS + i];
#pragma unroll
    for (uint32_t i = 0; i < CELLS_BLS; i++)
      state[i] = sbox_bls(state[i]);
    mds_multiply_bls(state, mds);
  }
}

// Per-block shared store for the Montgomery-form constants. fr_t has an empty
// constructor, so a __shared__ array of it is left uninitialized (as required) and
// then filled cooperatively below.
template <typename fr_t>
struct poseidon_bls_smem {
  fr_t rc[NUM_ROUND_CONSTANTS_BLS];
  fr_t mds[CELLS_BLS][CELLS_BLS];
};

template <typename fr_t>
__device__ __forceinline__ void load_consts_bls(poseidon_bls_smem<fr_t>& s) {
  for (uint32_t i = threadIdx.x; i < NUM_ROUND_CONSTANTS_BLS; i += blockDim.x)
    s.rc[i] = load_canonical_bls<fr_t>(poseidon_bls_round_constants[i]);
  for (uint32_t i = threadIdx.x; i < NUM_MDS_BLS; i += blockDim.x)
    s.mds[i / CELLS_BLS][i % CELLS_BLS] = load_canonical_bls<fr_t>(poseidon_bls_mds[i]);
  __syncthreads();
}

// hash_rows: one hash per output row; ingests the column (col_size BabyBear elems,
// column-major) 16 elements (two rate cells) at a time, carrying capacity cell 0.
// Matches CPU hash_elem_slice / unpadded_hash.
template <typename bls_t>
__global__ __launch_bounds__(512) void _poseidon_bls_rows(bls_t out[/*row_size*/],
                                                          const fr_t matrix[/*row_size*col_size*/],
                                                          size_t row_size,
                                                          uint32_t col_size) {
  size_t tid0 = (size_t)blockDim.x * blockIdx.x + threadIdx.x;

  __shared__ poseidon_bls_smem<bls_t> s_const;
  load_consts_bls<bls_t>(s_const);

  for (size_t tid = tid0; tid < row_size; tid += (size_t)gridDim.x * blockDim.x) {
    bls_t state[CELLS_BLS];
    state[0].zero();

    uint32_t i = 0;
    do {
#pragma unroll
      for (uint32_t j = CELLS_OUT_BLS; j < CELLS_BLS; j++) {
#pragma unroll
        for (uint32_t z = 0; z < state[j].len(); z++, i++) {
          fr_t val = (i < col_size) ? matrix[i * row_size + tid] : fr_t{0};
          state[j][z] = val;
        }
      }

#pragma unroll
      for (uint32_t j = CELLS_OUT_BLS; j < CELLS_BLS; j++)
        state[j] = bb31_to_mont_bls(state[j]);

      poseidon_bls_mix(state, s_const.rc, s_const.mds);
    } while (i < col_size);

    state[0].from();
    out[tid] = state[0];
  }
}

// hash_fold: out[i] = hash_pair(in[2i], in[2i+1]). Matches CPU hash_fold.
template <typename bls_t>
__global__ __launch_bounds__(512) void _poseidon_bls_fold(bls_t out[/*out_size*/],
                                                          const bls_t in[/*2*out_size*/],
                                                          size_t out_size) {
  size_t tid = (size_t)blockDim.x * blockIdx.x + threadIdx.x;

  __shared__ poseidon_bls_smem<bls_t> s_const;
  load_consts_bls<bls_t>(s_const);

  for (size_t i = tid; i < out_size; i += (size_t)gridDim.x * blockDim.x) {
    bls_t state[CELLS_BLS];
    state[0].zero();

#pragma unroll
    for (uint32_t j = CELLS_OUT_BLS; j < CELLS_BLS; j++)
      state[j] = in[(j - CELLS_OUT_BLS) + (i * CELLS_RATE_BLS)];

#pragma unroll
    for (uint32_t j = CELLS_OUT_BLS; j < CELLS_BLS; j++)
      state[j] = to_mont_bls(state[j]);

    poseidon_bls_mix(state, s_const.rc, s_const.mds);

    state[0].from();
    out[i] = state[0];
  }
}
