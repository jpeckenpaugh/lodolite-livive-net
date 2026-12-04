//! Standalone M1 harness for the Tiny 2.1 benchmark.
//!
//! The crate intentionally contains no model data. `TINY.BIN` is loaded at
//! runtime through `--model` or `TINY_BIN`.

pub mod compare;
pub mod forward;
pub mod pack;
pub mod parity;
pub mod quant;
pub mod reference;

/// The M1 evaluation prompt.
pub const FRANCE_PROMPT: &str = "What is the capital of France?";

/// The expected greedy answer from the Rust reference.
pub const FRANCE_ANSWER: &str = "The capital of France is Paris.";
