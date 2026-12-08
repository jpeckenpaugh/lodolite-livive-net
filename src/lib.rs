//! # lodolite
//!
//! A deterministic, bit-exact, zero-allocation simulation of a minimal
//! `INT8` Neural Processing Unit built around a `16 × 16` weight-stationary
//! systolic array.
//!
//! The crate models physical synchronous hardware as a pure state machine.
//! Every [`MacCore`] is a `Copy` finite-state machine, and [`VirtualNpu::step`]
//! is a strict two-phase clock step: the whole grid is snapshotted before any
//! register is committed, so data can never teleport across wires within a
//! single tick. This makes every register, wire, and diagonal wavefront
//! inspectable on every clock edge.
//!
//! ## Array orientation
//!
//! - Array **row** is the reduction index `k`; array **column** is the output
//!   channel `n`. Core `(k, n)` parks weight `B[k][n]`.
//! - The array computes `C[m][n] = Σ_k A[m][k] * B[k][n]`.
//! - Activations stream west → east (`i8`); partial sums accumulate
//!   north → south and exit at the south edge.
//!
//! A single `16 × 16 × 16` GEMM takes [`COMPUTE_CYCLES`] compute ticks and
//! [`TILE_TOTAL_CYCLES`] ticks including the [`LOAD_CYCLES`] weight load.
//!
//! ## Example
//!
//! ```
//! use lodolite::{ControlSignal, Int8, MacCore};
//!
//! let mut core = MacCore::<Int8>::new();
//! core.weight = 3;
//! core.tick(ControlSignal::Compute, 4, 0, 0);
//! assert_eq!(core.psum, 12);
//! ```
//!
//! ## Features
//!
//! This crate is unconditional `#![no_std]`, has no runtime dependencies, and
//! forbids `unsafe` code.

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod array;
pub mod mac;
pub mod mesh;
pub mod precision;
pub mod scheduler;

pub use array::{BoundaryIn, CoreState, Counters, VirtualNpu};
pub use mac::{ControlSignal, MacCore};
pub use mesh::{LodoliteMesh, MeshCounters};
pub use precision::{Int16, Int2, Int4, Int8, Precision, PrecisionKind, Ternary};
pub use scheduler::{conv3x3, conv3x3_streamed, gemm_i8, gemm_i8_shadowed, gemm_i8_streamed};

/// Edge length of the square systolic array (rows and columns).
pub const DIM: usize = 16;

/// Virtual clock frequency in hertz (500 MHz).
pub const CLOCK_HZ: u64 = 500_000_000;

/// Duration of one virtual clock cycle in nanoseconds.
pub const CYCLE_NS: f64 = 2.0;

/// Raw multiply-accumulate operations performed by the array per cycle
/// (`DIM * DIM`).
pub const MACS_PER_CYCLE: u64 = 256;

/// Cycles required to shift a full weight tile into the array (`DIM`).
pub const LOAD_CYCLES: u64 = 16;

/// Pipeline fill cycles for one compute wave (`DIM - 1`).
pub const FILL_CYCLES: u64 = 15;

/// Compute ticks for one tile, including the output-pin stage (`3 * DIM - 1`).
pub const COMPUTE_CYCLES: u64 = 47;

/// Compute ticks for one tile; alias of [`COMPUTE_CYCLES`].
pub const TILE_COMPUTE_CYCLES: u64 = 47;

/// Total ticks for one tile including weight load (`4 * DIM - 1`).
pub const TILE_TOTAL_CYCLES: u64 = 63;
