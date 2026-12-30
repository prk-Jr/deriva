//! Whether a network is training or being evaluated, shared by its layers.

use std::cell::Cell;
use std::rc::Rc;

/// The two phases a mode can be in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Training: dropout drops, batch normalization uses and updates the
    /// statistics of each batch.
    Train,
    /// Evaluation: dropout passes values through, batch normalization uses
    /// its running statistics and changes nothing.
    Eval,
}

/// A handle to one phase, shared by every layer built with it.
///
/// Cloning gives another handle to the *same* phase, so switching it once
/// switches every layer of a network. A new mode starts in
/// [`Phase::Eval`]: a model that is built and called predicts the same
/// way every time, and training must ask for [`Phase::Train`].
#[derive(Debug, Clone)]
pub struct Mode {
    phase: Rc<Cell<Phase>>,
}

impl Default for Mode {
    fn default() -> Self {
        Self::new()
    }
}

impl Mode {
    /// A new mode in [`Phase::Eval`].
    pub fn new() -> Self {
        Self {
            phase: Rc::new(Cell::new(Phase::Eval)),
        }
    }

    /// The current phase.
    pub fn phase(&self) -> Phase {
        self.phase.get()
    }

    /// Switches every layer sharing this mode.
    pub fn set(&self, phase: Phase) {
        self.phase.set(phase);
    }

    /// Runs `run` in [`Phase::Train`], then restores the previous phase,
    /// also if `run` returns early or panics.
    pub fn training<R>(&self, run: impl FnOnce() -> R) -> R {
        self.during(Phase::Train, run)
    }

    /// Runs `run` in [`Phase::Eval`], then restores the previous phase,
    /// also if `run` returns early or panics.
    pub fn evaluating<R>(&self, run: impl FnOnce() -> R) -> R {
        self.during(Phase::Eval, run)
    }

    fn during<R>(&self, phase: Phase, run: impl FnOnce() -> R) -> R {
        let _restore = Restore {
            phase: Rc::clone(&self.phase),
            previous: self.phase.replace(phase),
        };
        run()
    }
}

/// Puts the previous phase back when dropped, which happens on every way
/// out of [`Mode::training`] and [`Mode::evaluating`].
struct Restore {
    phase: Rc<Cell<Phase>>,
    previous: Phase,
}

impl Drop for Restore {
    fn drop(&mut self) {
        self.phase.set(self.previous);
    }
}
