//! **7z-MAQ — model-aware quantized archive.**
//!
//! A lossless container for *already quantized* model weights, built so an
//! inference engine can decode one region without decoding the rest.
//!
//! The two design decisions this crate exists to keep:
//!
//! * **No monolithic solid archive.** Every block is independently compressed
//!   and CRC-checked; selective access is the default, not a special mode.
//! * **No fixed codec.** RAW / LZ4 / LZMA per block, chosen by measuring the
//!   codec on the tensor's own bytes and minimising `decode_time + bytes/disk`
//!   for one selectively accessed block (see [`codec::pick`]).
//!
//! Losslessness is byte-for-byte on the quantized representation: conversion
//! never requantizes, rescales or reorders. `Reader::extract` rebuilds the
//! source GGUF, and the reader CRC-checks every block it decodes.
//!
//! ```no_run
//! # use infernix_maq::reader::MaqArchive;
//! let a = MaqArchive::open("model.maq")?;
//! // One expert slab, one decompress, nothing else touched:
//! let t = a.tensor("blk.0.ffn_gate_exps.weight").unwrap();
//! let block = a.read_block(t.first_block + 7)?;
//! # Ok::<(), std::io::Error>(())
//! ```

pub mod codec;
pub mod direct;
pub mod format;
pub mod gguf;
pub mod reader;
pub mod writer;

pub use codec::pick as pick_codec;
pub use format::{codec_id, BlockEntry, FileHeader, SuperblockEntry, TensorEntry};
pub use reader::MaqArchive;
pub use writer::{write, Stats, TensorIn, WriteOptions};
