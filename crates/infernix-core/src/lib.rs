//! Infernix Core — types, configuration, and error definitions.

pub mod types;
pub mod config;
pub mod error;

pub use types::*;
pub use config::InfernixConfig;
pub use error::{InfernixError, Result};
