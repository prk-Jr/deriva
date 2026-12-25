//! A small forward execution engine.

pub mod backend;
pub mod fusion;
pub mod graph;
pub mod memory;
pub mod model;
pub mod training;

pub use backend::CpuBackend;
