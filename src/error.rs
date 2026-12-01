//! Crate error type.

/// Errors returned by this crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An argument is outside the domain the routine accepts (discorpy's
    /// `ValueError`).
    #[error("invalid parameter: {0}")]
    InvalidParam(String),
    /// A numerical routine did not reach a usable result.
    #[error("numerical failure: {0}")]
    Numerical(String),
}

/// Crate result alias.
pub type Result<T> = std::result::Result<T, Error>;
