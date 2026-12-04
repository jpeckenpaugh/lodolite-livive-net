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
    /// Latch the west activation and accumulate one product.
    Compute,
}

/// One weight-stationary multiply-accumulate processing element.
///
/// Register layout (8 bytes total):
///
/// | Field       | Type | Bytes | Role                                              |
/// |-------------|------|-------|---------------------------------------------------|
/// | `act_latch` | `i8` | 1     | Western activation latch (east-bound output)      |
/// | `weight`    | `i8` | 1     | Stationary weight (south-bound during load)       |
/// | `psum`      | `i32`| 4     | Accumulator and south-neighbor-readable latch     |
///
/// The remaining 2 bytes are padding. `psum` never saturates or requantizes:
/// the worst-case magnitude over one tile is `16 * 128 * 128 = 262_144`,
/// which fits comfortably in `i32`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MacCore {
    /// Activation latched from the west neighbor (or west boundary).
    pub act_latch: i8,
    /// Stationary weight latched from the north neighbor (or north boundary).
    pub weight: i8,
    /// Partial-sum accumulator; also the value read by the south neighbor.
    pub psum: i32,
}

impl MacCore {
    /// Creates a core with all registers zeroed.
    ///
    /// Zero weights are valid: there is no per-core `loaded` flag.
    pub const fn new() -> Self {
        Self {
            act_latch: 0,
            weight: 0,
            psum: 0,
        }
    }

    /// Advances the core by one pure finite-state-machine tick.
    ///
    /// All inputs are the **previous** tick's snapshot values from the west
    /// and north neighbors (or array boundaries). Per-signal semantics:
    ///
    /// - [`ControlSignal::Stall`]: no register changes.
    /// - [`ControlSignal::LoadWeight`]: `weight = north_weight`; `act_latch`
    ///   and `psum` are unchanged.
    /// - [`ControlSignal::Compute`]: `act_latch = west_act` and
    ///   `psum = north_psum + west_act as i32 * weight as i32`.
    #[inline]
    pub fn tick(&mut self, ctrl: ControlSignal, west_act: i8, north_psum: i32, north_weight: i8) {
        match ctrl {
            ControlSignal::Stall => {}
            ControlSignal::LoadWeight => {
                self.weight = north_weight;
            }
            ControlSignal::Compute => {
                self.act_latch = west_act;
                self.psum = north_psum + (west_act as i32) * (self.weight as i32);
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
        let mut core = MacCore::new();
        core.weight = 3;
        core.tick(ControlSignal::Compute, 4, 10, 0);
        assert_eq!(core.act_latch, 4);
        assert_eq!(core.psum, 22);
        core.tick(ControlSignal::Compute, 2, 22, 0);
        assert_eq!(core.psum, 28);
    }

    #[test]
    fn load_weight_shifts_only_weight() {
        let mut core = MacCore {
            act_latch: 7,
            weight: 1,
            psum: 99,
        };
        core.tick(ControlSignal::LoadWeight, 5, 42, -9);
        assert_eq!(core.weight, -9);
        assert_eq!(core.act_latch, 7);
        assert_eq!(core.psum, 99);
    }

    #[test]
    fn stall_freezes_all_registers() {
        let mut core = MacCore {
            act_latch: 7,
            weight: 1,
            psum: 99,
        };
        let before = core;
        core.tick(ControlSignal::Stall, 5, 42, -9);
        assert_eq!(core, before);
    }

    #[test]
    fn zero_weight_is_valid() {
        let mut core = MacCore::new();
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
}
