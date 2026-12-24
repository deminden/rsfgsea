pub mod algo;
mod algo_support;
pub mod bindings;
pub mod blitz;
mod blitz_gamma;
mod blitz_mpmath;
pub mod core;
pub mod decor;
mod esruler_compat;
mod fastgsea_compat;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
mod gpu_algo;
pub mod io;
mod keyword;
mod legacy;
mod multilevel;
mod options;
pub mod plot;
pub mod prelude;
mod rng_compat;

#[cfg(feature = "gpu")]
pub use gpu::GpuEngine;

pub use crate::algo::*;
pub use crate::bindings::*;
pub use crate::core::*;
pub use crate::keyword::Keyword;
pub use crate::options::FgseaOptions;
pub use crate::plot::*;
pub use crate::rng_compat::RSampleKind;
