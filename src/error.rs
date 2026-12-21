// Rust guideline compliant 2026-02-21

//! Canonical error type for `piper-lcars`.
//!
//! Errors wrap a private [`ErrorKind`] and a captured [`Backtrace`] so callers
//! can inspect broad failure categories without depending on internal variants.

use std::backtrace::Backtrace;
use std::fmt::{self, Display, Formatter};

/// Failure returned when loading embedded assets, synthesizing speech, or
/// writing audio output.
#[derive(Debug)]
pub struct Error {
    kind: ErrorKind,
    backtrace: Backtrace,
}

#[derive(Debug)]
pub(crate) enum ErrorKind {
    Io(std::io::Error),
    InvalidAsset(String),
    Synthesis(String),
}

impl Error {
    /// Creates an asset-format error with a diagnostic message.
    pub(crate) fn invalid_asset(msg: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::InvalidAsset(msg.into()),
            backtrace: Backtrace::capture(),
        }
    }

    /// Creates a synthesis error with a diagnostic message.
    pub(crate) fn synthesis(msg: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Synthesis(msg.into()),
            backtrace: Backtrace::capture(),
        }
    }

    /// Returns `true` if this error originated from an I/O operation.
    #[must_use]
    pub const fn is_io(&self) -> bool {
        matches!(self.kind, ErrorKind::Io(_))
    }

    /// Returns `true` if an embedded or supplied model/lexicon asset was invalid.
    #[must_use]
    pub const fn is_invalid_asset(&self) -> bool {
        matches!(self.kind, ErrorKind::InvalidAsset(_))
    }

    /// Returns `true` if speech synthesis failed at runtime.
    #[must_use]
    pub const fn is_synthesis(&self) -> bool {
        matches!(self.kind, ErrorKind::Synthesis(_))
    }

    /// Returns the captured backtrace for diagnostics.
    pub const fn backtrace(&self) -> &Backtrace {
        &self.backtrace
    }
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ErrorKind::Io(err) => write!(f, "I/O error: {err}"),
            ErrorKind::InvalidAsset(msg) => write!(f, "invalid embedded asset: {msg}"),
            ErrorKind::Synthesis(msg) => write!(f, "synthesis error: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            ErrorKind::Io(err) => Some(err),
            ErrorKind::InvalidAsset(_) | ErrorKind::Synthesis(_) => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Self {
            kind: ErrorKind::Io(err),
            backtrace: Backtrace::capture(),
        }
    }
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<Error>();
