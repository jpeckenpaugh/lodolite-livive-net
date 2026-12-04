//! Standalone M2 harness for the Tiny 2.1 benchmark.
//!
//! The crate intentionally contains no model data and no scenario data.
//! `TINY.BIN` is loaded at runtime through `--model` or `TINY_BIN`, and the
//! evaluation questions through `--scenarios`.

pub mod batch;
pub mod compare;
pub mod eval;
pub mod forward;
pub mod pack;
pub mod parity;
pub mod profile;
pub mod quant;
pub mod reference;
pub mod report;
pub mod scenarios;

/// The M1 evaluation prompt, also used for `--batch 1` without `--scenarios`.
pub const FRANCE_PROMPT: &str = "What is the capital of France?";

/// The expected greedy answer from the Rust reference.
pub const FRANCE_ANSWER: &str = "The capital of France is Paris.";
