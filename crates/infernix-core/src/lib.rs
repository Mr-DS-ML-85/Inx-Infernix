//! Infernix Core — types, configuration, and error definitions.

pub mod types;
pub mod config;
pub mod error;
pub mod suffix_draft;

pub use types::*;
pub use config::InfernixConfig;
pub use error::{InfernixError, Result};

/// Whether a boolean switch in the environment is on: set to anything but
/// `0`, `false`, `off`, `no` or the empty string. CLI bool flags export
/// `true` / `false`, so a bare presence check would read `--flag=false` as on.
pub fn env_on(key: &str) -> bool {
    std::env::var(key).map_or(false, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "off" | "no"))
}
