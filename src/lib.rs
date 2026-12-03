#![warn(missing_docs)]
#![doc = include_str!("../README.md")]

pub mod full_rank_rectangular_hnf;
pub mod full_rank_square_hnf;
pub mod general_hnf;
pub mod hnf_ops;
pub mod hnf_verify;
pub mod hnf_witness;
pub mod integer_ops;
pub mod input;
pub mod matrix;
pub mod modular_matrix;
pub mod pernet_stein;
pub mod rank;
pub mod rank_deficient;
pub mod solve;
pub mod unimodular;

pub use general_hnf::{col_hnf_general_simple as col_hnf, row_hnf_general_simple as row_hnf};

#[cfg(feature = "bench-profile")]
pub mod bench_profile;
pub mod projection_hnf;

mod projection_crt;
mod word_hnf;

pub mod smith;
pub use smith::{smith_invariants, smith_decomposition, SmithDecomposition};
