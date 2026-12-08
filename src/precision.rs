//! Precision types and traits for the systolic array.
//!
//! Each precision implements [`Precision`], defining the element register type
//! (`Elem`), accumulator register type (`Acc`), value range, multiply-accumulate
//! operation, and packed byte size for bandwidth modeling.

use core::fmt::Debug;
use core::ops::Add;

/// Runtime-selectable precision identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionKind {
    /// 2-bit signed integer `[-2, 1]`, 4 elements per byte.
    Int2,
    /// Ternary `{-1, 0, +1}` with 2-bit packing, 4 elements per byte.
    Ternary,
    /// 4-bit signed integer `[-8, 7]`, 2 elements per byte.
    Int4,
    /// 8-bit signed integer `[-128, 127]`, 1 element per byte.
    Int8,
    /// 16-bit signed integer `[-32768, 32767]`, 2 bytes per element.
    Int16,
}

/// Trait abstracting over weight/activation element precision and accumulator width.
pub trait Precision: Copy + Default + Debug + Eq + PartialEq + Send + Sync + 'static {
    /// Register type for activations and weights.
    type Elem: Copy + Default + Debug + Eq + PartialEq + Send + Sync + 'static;
    /// Register type for partial-sum accumulators.
    type Acc: Copy
        + Default
        + Debug
        + Eq
        + PartialEq
        + Add<Output = Self::Acc>
        + Send
        + Sync
        + 'static;

    /// Human-readable precision name.
    const NAME: &'static str;
    /// Bit width per element (2 for INT2/Ternary, 4 for INT4, 8 for INT8, 16 for INT16).
    const BITS: usize;
    /// Minimum representable element value.
    const MIN_VAL: i32;
    /// Maximum representable element value.
    const MAX_VAL: i32;
    /// Zero element value.
    const ZERO: Self::Elem;
    /// Zero accumulator value.
    const ZERO_ACC: Self::Acc;

    /// Multiply-accumulate: `acc + act * weight`.
    fn mac(acc: Self::Acc, act: Self::Elem, weight: Self::Elem) -> Self::Acc;

    /// Clamp an `i32` value into the valid `[MIN_VAL, MAX_VAL]` range of `Elem`.
    fn clamp(val: i32) -> Self::Elem;

    /// Convert an `Elem` to `i64` for reference comparisons.
    fn elem_to_i64(val: Self::Elem) -> i64;

    /// Convert an `Acc` to `i64` for reference comparisons.
    fn acc_to_i64(val: Self::Acc) -> i64;

    /// Convert an `i64` to `Acc`.
    fn acc_from_i64(val: i64) -> Self::Acc;

    /// Number of packed bytes required to store `num_elements` weights/activations.
    fn packed_bytes(num_elements: usize) -> u64;
}

/// 2-bit signed integer `[-2, 1]` (two's complement, 4 elements per byte), `i32` accumulator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Int2;

/// Ternary `{-1, 0, +1}` (2-bit packed, 4 elements per byte), `i32` accumulator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ternary;

/// 4-bit signed integer `[-8, 7]` (2 elements per byte), `i32` accumulator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Int4;

/// 8-bit signed integer `[-128, 127]` (1 element per byte), `i32` accumulator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Int8;

/// 16-bit signed integer `[-32768, 32767]` (2 bytes per element), `i64` accumulator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Int16;

impl Precision for Int2 {
    type Elem = i8;
    type Acc = i32;

    const NAME: &'static str = "INT2";
    const BITS: usize = 2;
    const MIN_VAL: i32 = -2;
    const MAX_VAL: i32 = 1;
    const ZERO: i8 = 0;
    const ZERO_ACC: i32 = 0;

    #[inline]
    fn mac(acc: i32, act: i8, weight: i8) -> i32 {
        acc + (act as i32) * (weight as i32)
    }

    #[inline]
    fn clamp(val: i32) -> i8 {
        val.clamp(Self::MIN_VAL, Self::MAX_VAL) as i8
    }

    #[inline]
    fn elem_to_i64(val: i8) -> i64 {
        val as i64
    }

    #[inline]
    fn acc_to_i64(val: i32) -> i64 {
        val as i64
    }

    #[inline]
    fn acc_from_i64(val: i64) -> i32 {
        val as i32
    }

    #[inline]
    fn packed_bytes(num_elements: usize) -> u64 {
        (num_elements as u64 + 3) / 4
    }
}

impl Precision for Ternary {
    type Elem = i8;
    type Acc = i32;

    const NAME: &'static str = "Ternary";
    const BITS: usize = 2;
    const MIN_VAL: i32 = -1;
    const MAX_VAL: i32 = 1;
    const ZERO: i8 = 0;
    const ZERO_ACC: i32 = 0;

    #[inline]
    fn mac(acc: i32, act: i8, weight: i8) -> i32 {
        acc + (act as i32) * (weight as i32)
    }

    #[inline]
    fn clamp(val: i32) -> i8 {
        val.clamp(Self::MIN_VAL, Self::MAX_VAL) as i8
    }

    #[inline]
    fn elem_to_i64(val: i8) -> i64 {
        val as i64
    }

    #[inline]
    fn acc_to_i64(val: i32) -> i64 {
        val as i64
    }

    #[inline]
    fn acc_from_i64(val: i64) -> i32 {
        val as i32
    }

    #[inline]
    fn packed_bytes(num_elements: usize) -> u64 {
        (num_elements as u64 + 3) / 4
    }
}

impl Precision for Int4 {
    type Elem = i8;
    type Acc = i32;

    const NAME: &'static str = "INT4";
    const BITS: usize = 4;
    const MIN_VAL: i32 = -8;
    const MAX_VAL: i32 = 7;
    const ZERO: i8 = 0;
    const ZERO_ACC: i32 = 0;

    #[inline]
    fn mac(acc: i32, act: i8, weight: i8) -> i32 {
        acc + (act as i32) * (weight as i32)
    }

    #[inline]
    fn clamp(val: i32) -> i8 {
        val.clamp(Self::MIN_VAL, Self::MAX_VAL) as i8
    }

    #[inline]
    fn elem_to_i64(val: i8) -> i64 {
        val as i64
    }

    #[inline]
    fn acc_to_i64(val: i32) -> i64 {
        val as i64
    }

    #[inline]
    fn acc_from_i64(val: i64) -> i32 {
        val as i32
    }

    #[inline]
    fn packed_bytes(num_elements: usize) -> u64 {
        (num_elements as u64 + 1) / 2
    }
}

impl Precision for Int8 {
    type Elem = i8;
    type Acc = i32;

    const NAME: &'static str = "INT8";
    const BITS: usize = 8;
    const MIN_VAL: i32 = -128;
    const MAX_VAL: i32 = 127;
    const ZERO: i8 = 0;
    const ZERO_ACC: i32 = 0;

    #[inline]
    fn mac(acc: i32, act: i8, weight: i8) -> i32 {
        acc + (act as i32) * (weight as i32)
    }

    #[inline]
    fn clamp(val: i32) -> i8 {
        val.clamp(Self::MIN_VAL, Self::MAX_VAL) as i8
    }

    #[inline]
    fn elem_to_i64(val: i8) -> i64 {
        val as i64
    }

    #[inline]
    fn acc_to_i64(val: i32) -> i64 {
        val as i64
    }

    #[inline]
    fn acc_from_i64(val: i64) -> i32 {
        val as i32
    }

    #[inline]
    fn packed_bytes(num_elements: usize) -> u64 {
        num_elements as u64
    }
}

impl Precision for Int16 {
    type Elem = i16;
    type Acc = i64;

    const NAME: &'static str = "INT16";
    const BITS: usize = 16;
    const MIN_VAL: i32 = -32_768;
    const MAX_VAL: i32 = 32_767;
    const ZERO: i16 = 0;
    const ZERO_ACC: i64 = 0;

    #[inline]
    fn mac(acc: i64, act: i16, weight: i16) -> i64 {
        acc + (act as i64) * (weight as i64)
    }

    #[inline]
    fn clamp(val: i32) -> i16 {
        val.clamp(Self::MIN_VAL, Self::MAX_VAL) as i16
    }

    #[inline]
    fn elem_to_i64(val: i16) -> i64 {
        val as i64
    }

    #[inline]
    fn acc_to_i64(val: i64) -> i64 {
        val
    }

    #[inline]
    fn acc_from_i64(val: i64) -> i64 {
        val
    }

    #[inline]
    fn packed_bytes(num_elements: usize) -> u64 {
        (num_elements as u64) * 2
    }
}
