//! CPU-control-path tail profiler.
//!
//! Only wall-clock durations of the host CPU path are recorded. The profiler is
//! disabled for accelerator runs, so enabling it cannot change numerical
//! results. One-time packing is outside the measured region.

use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Linear,
    Attention,
    NormSoftmax,
    Other,
}

/// Accumulated host nanoseconds per phase.
#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub enabled: bool,
    pub linear_ns: u128,
    pub attention_ns: u128,
    pub norm_softmax_ns: u128,
    pub other_ns: u128,
}

impl Profile {
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    pub fn disabled() -> Self {
        Self::default()
    }

    /// Begin a timed region, if enabled.
    pub fn start(&self) -> Option<Instant> {
        if self.enabled {
            Some(Instant::now())
        } else {
            None
        }
    }

    /// End a timed region begun with [`Profile::start`].
    pub fn stop(&mut self, phase: Phase, started: Option<Instant>) {
        let Some(started) = started else {
            return;
        };
        let ns = started.elapsed().as_nanos();
        match phase {
            Phase::Linear => self.linear_ns += ns,
            Phase::Attention => self.attention_ns += ns,
            Phase::NormSoftmax => self.norm_softmax_ns += ns,
            Phase::Other => self.other_ns += ns,
        }
    }

    pub fn total_ns(&self) -> u128 {
        self.linear_ns + self.attention_ns + self.norm_softmax_ns + self.other_ns
    }

    pub fn add(&mut self, other: &Profile) {
        self.linear_ns += other.linear_ns;
        self.attention_ns += other.attention_ns;
        self.norm_softmax_ns += other.norm_softmax_ns;
        self.other_ns += other.other_ns;
    }

    pub fn median(mut samples: Vec<Profile>) -> Profile {
        if samples.is_empty() {
            return Profile::disabled();
        }
        samples.sort_by_key(|p| p.total_ns());
        samples.swap_remove(samples.len() / 2)
    }

    pub fn fraction(&self, phase: Phase) -> f64 {
        let total = self.total_ns();
        if total == 0 {
            return 0.0;
        }
        let part = match phase {
            Phase::Linear => self.linear_ns,
            Phase::Attention => self.attention_ns,
            Phase::NormSoftmax => self.norm_softmax_ns,
            Phase::Other => self.other_ns,
        };
        part as f64 / total as f64
    }
}

pub fn secs_to_ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}
