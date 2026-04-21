//! Burn backend tensor tests (vendored from upstream burn 0.21.0-pre.3).
//!
//! See tests/upstream/NOTICE.md for provenance.

#![recursion_limit = "256"]
#![allow(clippy::single_range_in_vec_init)]

extern crate alloc;

pub type FloatElem = f32;
#[allow(unused)]
pub type IntElem = i32;

#[path = "upstream/common/backend.rs"]
mod backend;
pub use backend::*;

#[path = "upstream/common/tensor.rs"]
mod tensor;
