//! Learning-rate schedules: a multiplier of the base rate for every step.

use std::f64::consts::PI;

use deriva_nn::NnError;

/// The shape of a schedule after any warmup. `t` counts steps from the end
/// of the warmup, starting at 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Schedule {
    /// Always 1.
    Constant,
    /// `gamma` to the power of the number of whole `every`-step blocks done.
    Step {
        /// Steps per block; at least 1.
        every: usize,
        /// The factor per block, above 0 and at most 1.
        gamma: f64,
    },
    /// Half a cosine wave from 1 down to `floor` over `total` steps, then
    /// `floor` for ever.
    Cosine {
        /// Steps from 1 to `floor`; at least 1.
        total: usize,
        /// The final multiplier, from 0 to 1.
        floor: f64,
    },
}

/// A linear warmup followed by a [`Schedule`]. Built only through
/// [`LrSchedule::new`], so its settings are always valid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LrSchedule {
    warmup: usize,
    main: Schedule,
}

impl LrSchedule {
    /// No warmup and a constant multiplier of 1: the base rate unchanged.
    pub fn constant() -> Self {
        Self {
            warmup: 0,
            main: Schedule::Constant,
        }
    }

    /// `warmup` steps rising linearly to 1 (0 for none), then `main`.
    ///
    /// # Errors
    ///
    /// [`NnError::Zero`] for a step block or cosine length of 0, and
    /// [`NnError::InvalidSetting`] for a `gamma` outside (0, 1] or a `floor`
    /// outside [0, 1].
    pub fn new(warmup: usize, main: Schedule) -> Result<Self, NnError> {
        match main {
            Schedule::Constant => {}
            Schedule::Step { every, gamma } => {
                if every == 0 {
                    return Err(NnError::Zero {
                        what: "steps per block",
                    });
                }
                if !(gamma > 0.0 && gamma <= 1.0) {
                    let name = "gamma";
                    return Err(NnError::InvalidSetting { name, value: gamma });
                }
            }
            Schedule::Cosine { total, floor } => {
                if total == 0 {
                    return Err(NnError::Zero {
                        what: "cosine steps",
                    });
                }
                if !(0.0..=1.0).contains(&floor) {
                    let name = "floor";
                    return Err(NnError::InvalidSetting { name, value: floor });
                }
            }
        }
        Ok(Self { warmup, main })
    }

    /// The number of warmup steps.
    pub fn warmup(&self) -> usize {
        self.warmup
    }

    /// The schedule after the warmup.
    pub fn main(&self) -> Schedule {
        self.main
    }

    /// The multiplier of the base rate for the update numbered `step`,
    /// counting the first update as step 0.
    pub fn factor(&self, step: usize) -> f64 {
        if step < self.warmup {
            // Step 0 gets 1/W, not 0: an update with rate 0 would be wasted.
            return (step + 1) as f64 / self.warmup as f64;
        }
        let t = step - self.warmup;
        match self.main {
            Schedule::Constant => 1.0,
            Schedule::Step { every, gamma } => {
                gamma.powi(i32::try_from(t / every).unwrap_or(i32::MAX))
            }
            Schedule::Cosine { total, floor } => {
                if t >= total {
                    floor
                } else {
                    let wave = 1.0 + (PI * t as f64 / total as f64).cos();
                    floor + 0.5 * (1.0 - floor) * wave
                }
            }
        }
    }
}
