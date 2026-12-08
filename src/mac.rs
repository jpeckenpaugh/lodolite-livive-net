//! Single processing element of the systolic array.
//!
//! A [`MacCore`] is a pure, deterministic finite-state machine with no
//! heap allocation, no control branching beyond the supplied
//! [`ControlSignal`], and an 8-byte register footprint.

/// Control signal presented uniformly to every processing element.
///
/// The variants are exclusive per tick: exactly one operation happens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ControlSignal {
    /// Freeze all registers; no state changes.
    #[default]
    Stall,
    /// Shift the weight register one row south, taking `north_weight`.
    LoadWeight,
    /// Shift the shadow weight register one row south, taking `north_shadow`.
    LoadShadow,
    /// Latch the west activation and accumulate one product.
    Compute,
    /// Accumulate one product while shifting in a shadow weight.
    ///
    /// The compute registers behave exactly as for [`ControlSignal::Compute`];
    /// in addition, `shadow_weight = north_shadow`. This is a compute tick and
    /// drives the south output-pin stage.
    ComputeLoadShadow,
    /// Promote the shadow weight to the active weight register.
    ///
    /// `weight = shadow_weight`; all other registers are unchanged. Costs one
    /// cycle.
    SwapWeight,
}

impl ControlSignal {
    /// Returns `true` for the signals that perform a compute step.
    ///
    /// This is `true` for [`ControlSignal::Compute`] and
    /// [`ControlSignal::ComputeLoadShadow`]; the array uses it to drive the
    /// south output-pin stage and the compute-cycle counter.
    pub const fn is_compute(self) -> bool {
        matches!(
            self,
            ControlSignal::Compute | ControlSignal::ComputeLoadShadow
        )
    }

    /// Returns `true` for the signals that only update a shadow weight.
    ///
    /// Used by the v1 [`MacCore::tick`] wrapper to reject the new variants in
    /// debug builds.
    pub(crate) const fn is_shadow(self) -> bool {
        matches!(
            self,
            ControlSignal::LoadShadow
                | ControlSignal::ComputeLoadShadow
                | ControlSignal::SwapWeight
        )
    }
}

use crate::precision::{Int8, Precision};

/// One weight-stationary multiply-accumulate processing element.
///
/// Register layout (8 bytes total):
///
/// | Field           | Type | Bytes | Role                                              |
/// |-----------------|------|-------|---------------------------------------------------|
/// | `act_latch`     | `i8` | 1     | Western activation latch (east-bound output)      |
/// | `weight`        | `i8` | 1     | Stationary weight (south-bound during load)       |
/// | `shadow_weight` | `i8` | 1     | Shadow weight for overlapped loading              |
/// | `psum`          | `i32`| 4     | Accumulator and south-neighbor-readable latch     |
///
/// The remaining byte is padding. `psum` never saturates or requantizes:
/// the worst-case magnitude over one array is `16 * 128 * 128 = 262_144`, and
/// a K=32 chain of two arrays reaches `32 * 128 * 128 = 524_288`; both fit
/// comfortably in `i32`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MacCore<P: Precision = Int8> {
    /// Activation latched from the west neighbor (or west boundary).
    pub act_latch: P::Elem,
    /// Stationary weight latched from the north neighbor (or north boundary).
    pub weight: P::Elem,
    /// Shadow weight, promoted to `weight` by [`ControlSignal::SwapWeight`].
    pub shadow_weight: P::Elem,
    /// Partial-sum accumulator; also the value read by the south neighbor.
    pub psum: P::Acc,
}

impl<P: Precision> MacCore<P> {
    /// Creates a core with all registers zeroed.
    ///
    /// Zero weights are valid: there is no per-core `loaded` flag.
    pub const fn new() -> Self {
        Self {
            act_latch: P::ZERO,
            weight: P::ZERO,
            shadow_weight: P::ZERO,
            psum: P::ZERO_ACC,
        }
    }

    /// Advances the core by one v1-compatible finite-state-machine tick.
    ///
    /// This is a wrapper around [`MacCore::tick_with_shadow`] with
    /// `north_shadow = P::ZERO`. It `debug_assert!`s that `ctrl` is not a shadow
    /// variant; release builds do not panic.
    ///
    /// Per-signal semantics for the v1 signals:
    ///
    /// - [`ControlSignal::Stall`]: no register changes.
    /// - [`ControlSignal::LoadWeight`]: `weight = north_weight`; `act_latch`
    ///   and `psum` are unchanged.
    /// - [`ControlSignal::Compute`]: `act_latch = west_act` and
    ///   `psum = north_psum + west_act * weight`.
    #[inline]
    pub fn tick(
        &mut self,
        ctrl: ControlSignal,
        west_act: P::Elem,
        north_psum: P::Acc,
        north_weight: P::Elem,
    ) {
        debug_assert!(!ctrl.is_shadow(), "v1 tick called with a shadow signal");
        self.tick_with_shadow(ctrl, west_act, north_psum, north_weight, P::ZERO);
    }

    /// Advances the core by one full finite-state-machine tick.
    ///
    /// All inputs are the **previous** tick's snapshot values from the west
    /// and north neighbors (or array boundaries). Per-signal semantics:
    ///
    /// - [`ControlSignal::Stall`]: no register changes.
    /// - [`ControlSignal::LoadWeight`]: `weight = north_weight`; everything
    ///   else is unchanged (including `shadow_weight`).
    /// - [`ControlSignal::LoadShadow`]: `shadow_weight = north_shadow`;
    ///   everything else is unchanged.
    /// - [`ControlSignal::Compute`]: `act_latch = west_act` and
    ///   `psum = north_psum + west_act * weight`.
    /// - [`ControlSignal::ComputeLoadShadow`]: as `Compute`, and additionally
    ///   `shadow_weight = north_shadow`.
    /// - [`ControlSignal::SwapWeight`]: `weight = shadow_weight`; everything
    ///   else is unchanged.
    #[inline]
    pub fn tick_with_shadow(
        &mut self,
        ctrl: ControlSignal,
        west_act: P::Elem,
        north_psum: P::Acc,
        north_weight: P::Elem,
        north_shadow: P::Elem,
    ) {
        match ctrl {
            ControlSignal::Stall => {}
            ControlSignal::LoadWeight => {
                self.weight = north_weight;
            }
            ControlSignal::LoadShadow => {
                self.shadow_weight = north_shadow;
            }
            ControlSignal::Compute => {
                self.act_latch = west_act;
                self.psum = P::mac(north_psum, west_act, self.weight);
            }
            ControlSignal::ComputeLoadShadow => {
                self.act_latch = west_act;
                self.psum = P::mac(north_psum, west_act, self.weight);
                self.shadow_weight = north_shadow;
            }
            ControlSignal::SwapWeight => {
                self.weight = self.shadow_weight;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn compute_accumulates() {
        let mut core = MacCore::<Int8>::new();
        core.weight = 3;
        core.tick(ControlSignal::Compute, 4, 10, 0);
        assert_eq!(core.act_latch, 4);
        assert_eq!(core.psum, 22);
        core.tick(ControlSignal::Compute, 2, 22, 0);
        assert_eq!(core.psum, 28);
    }

    #[test]
    fn load_weight_shifts_only_weight() {
        let mut core = MacCore::<Int8> {
            act_latch: 7,
            weight: 1,
            shadow_weight: 5,
            psum: 99,
        };
        core.tick(ControlSignal::LoadWeight, 5, 42, -9);
        assert_eq!(core.weight, -9);
        assert_eq!(core.act_latch, 7);
        assert_eq!(core.shadow_weight, 5);
        assert_eq!(core.psum, 99);
    }

    #[test]
    fn stall_freezes_all_registers() {
        let mut core = MacCore::<Int8> {
            act_latch: 7,
            weight: 1,
            shadow_weight: 3,
            psum: 99,
        };
        let before = core;
        core.tick(ControlSignal::Stall, 5, 42, -9);
        assert_eq!(core, before);
    }

    #[test]
    fn zero_weight_is_valid() {
        let mut core = MacCore::<Int8>::new();
        core.tick(ControlSignal::Compute, 127, 5, 0);
        assert_eq!(core.weight, 0);
        assert_eq!(core.psum, 5);
        assert_eq!(core.act_latch, 127);
    }

    #[test]
    fn core_is_eight_bytes() {
        assert_eq!(size_of::<MacCore>(), 8);
    }

    #[test]
    fn default_signal_is_stall() {
        assert_eq!(ControlSignal::default(), ControlSignal::Stall);
    }

    #[test]
    fn is_compute_matches_new_variants() {
        assert!(!ControlSignal::Stall.is_compute());
        assert!(!ControlSignal::LoadWeight.is_compute());
        assert!(!ControlSignal::LoadShadow.is_compute());
        assert!(ControlSignal::Compute.is_compute());
        assert!(ControlSignal::ComputeLoadShadow.is_compute());
        assert!(!ControlSignal::SwapWeight.is_compute());
    }

    #[test]
    fn load_shadow_shifts_only_shadow() {
        let mut core = MacCore::<Int8> {
            act_latch: 7,
            weight: 1,
            shadow_weight: 5,
            psum: 99,
        };
        core.tick_with_shadow(ControlSignal::LoadShadow, 4, 42, -9, 33);
        assert_eq!(core.shadow_weight, 33);
        assert_eq!(core.weight, 1);
        assert_eq!(core.act_latch, 7);
        assert_eq!(core.psum, 99);
    }

    #[test]
    fn compute_load_shadow_computes_and_updates_shadow() {
        let mut core = MacCore::<Int8> {
            act_latch: 1,
            weight: 3,
            shadow_weight: 5,
            psum: 10,
        };
        core.tick_with_shadow(ControlSignal::ComputeLoadShadow, 4, 10, 0, -6);
        assert_eq!(core.act_latch, 4);
        assert_eq!(core.psum, 22);
        assert_eq!(core.weight, 3, "active weight must not change");
        assert_eq!(core.shadow_weight, -6);
    }

    #[test]
    fn compute_load_shadow_matches_compute_on_visible_registers() {
        let mut plain = MacCore::<Int8> {
            act_latch: 1,
            weight: -7,
            shadow_weight: 0,
            psum: 13,
        };
        let mut shadow = MacCore::<Int8> {
            act_latch: 1,
            weight: -7,
            shadow_weight: 0,
            psum: 13,
        };
        plain.tick_with_shadow(ControlSignal::Compute, 9, 13, 0, 0);
        shadow.tick_with_shadow(ControlSignal::ComputeLoadShadow, 9, 13, 0, 77);
        assert_eq!(plain.act_latch, shadow.act_latch);
        assert_eq!(plain.psum, shadow.psum);
        assert_eq!(plain.weight, shadow.weight);
        assert_eq!(shadow.shadow_weight, 77);
    }

    #[test]
    fn swap_weight_promotes_shadow_only() {
        let mut core = MacCore::<Int8> {
            act_latch: 7,
            weight: 1,
            shadow_weight: -12,
            psum: 99,
        };
        core.tick_with_shadow(ControlSignal::SwapWeight, 5, 42, -9, 3);
        assert_eq!(core.weight, -12);
        assert_eq!(core.act_latch, 7);
        assert_eq!(core.shadow_weight, -12);
        assert_eq!(core.psum, 99);
    }

    #[test]
    fn stall_does_not_change_shadow() {
        let mut core = MacCore::<Int8> {
            act_latch: 7,
            weight: 1,
            shadow_weight: 5,
            psum: 99,
        };
        let before = core;
        core.tick_with_shadow(ControlSignal::Stall, 5, 42, -9, 3);
        assert_eq!(core, before);
    }
}
