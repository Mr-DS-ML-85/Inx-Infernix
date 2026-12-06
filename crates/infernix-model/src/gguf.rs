//! GGUF binary file format reader with memory-mapped tensor loading.
//!
//! GGUF layout:
//!   magic:        4 bytes "GGUF"
//!   version:      u32
//!   n_tensors:    u64
//!   n_kv:         u64
//!   metadata:     key-value pairs
//!   tensor_info:  name, n_dims, shape[], dtype, offset
//!   tensor_data:  raw bytes (mmap-friendly)

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use infernix_core::{DType, InfernixError, Result};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

// GGUF metadata value types
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

// GGUF tensor types
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q4_1: u32 = 3;
const GGML_TYPE_Q5_0: u32 = 6;
const GGML_TYPE_Q5_1: u32 = 7;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q8_1: u32 = 9;
const GGML_TYPE_Q2_K: u32 = 10;
const GGML_TYPE_Q3_K: u32 = 11;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_Q5_K: u32 = 13;
const GGML_TYPE_Q6_K: u32 = 14;
const GGML_TYPE_Q8_K: u32 = 15;
const GGML_TYPE_IQ2_XXS: u32 = 16;
const GGML_TYPE_IQ2_XS: u32 = 17;
const GGML_TYPE_IQ3_XXS: u32 = 18;
const GGML_TYPE_IQ1_S: u32 = 19;
const GGML_TYPE_IQ4_NL: u32 = 20;
const GGML_TYPE_IQ3_S: u32 = 21;
const GGML_TYPE_IQ2_S: u32 = 22;
const GGML_TYPE_IQ4_XS: u32 = 23;
const GGML_TYPE_IQ1_M: u32 = 29;
const GGML_TYPE_BF16: u32 = 30;
const GGML_TYPE_TQ1_0: u32 = 34;
const GGML_TYPE_TQ2_0: u32 = 35;
const GGML_TYPE_MXFP4: u32 = 39;
const GGML_TYPE_NVFP4: u32 = 40;
const GGML_TYPE_Q1_0: u32 = 41;
const GGML_TYPE_Q2_0: u32 = 42;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub offset: u64,
    pub n_elements: usize,
    pub n_bytes: usize,
    /// Which file holds the data: 0 = the opened file, else `extra[file-1]`
    /// (a split shard or a sidecar such as a separate MTP GGUF).
    pub file: usize,
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetadataValue::Uint64(v) => Some(*v),
            MetadataValue::Uint32(v) => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            MetadataValue::Float32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            MetadataValue::Uint8(v) => Some(*v as usize),
            MetadataValue::Int8(v) => Some(*v as usize),
            MetadataValue::Uint16(v) => Some(*v as usize),
            MetadataValue::Int16(v) => Some(*v as usize),
            MetadataValue::Uint32(v) => Some(*v as usize),
            MetadataValue::Int32(v) => Some(*v as usize),
            MetadataValue::Uint64(v) => Some(*v as usize),
            MetadataValue::Int64(v) => Some(*v as usize),
            _ => None,
        }
    }
}

/// GGUF file reader with memory-mapped tensor access.
pub struct GgufReader {
    pub path: String,
    pub version: u32,
    pub n_tensors: u64,
    pub n_kv: u64,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    // Arc-wrapped so callers (llama_cuda's `HostBytes::Mapped` variant) can
    // hold a shared reference to the mmap without ferrying the whole
    // GgufReader around. Existing `&self.mmap[start..end]` slice sites still
    // work because `Arc<Mmap>: Deref<Target=Mmap>` and `Mmap: Deref<Target=[u8]>`.
    mmap: Arc<Mmap>,
    data_offset: usize,
    /// Further files whose tensors belong to this model: the other shards of
    /// a split GGUF (`-00002-of-00003.gguf` ...) and merged sidecars.
    extra: Vec<Shard>,
    /// Set when the model is a 7z-MAQ archive: tensor payloads come from the
    /// archive's per-block selective decoder instead of this mapping.
    maq: Option<std::sync::Arc<infernix_maq::MaqArchive<std::fs::File>>>,
    /// Further `.maq` parts of a shard-by-shard archive (`maq convert --part`).
    maq_parts: Vec<std::sync::Arc<infernix_maq::MaqArchive<std::fs::File>>>,
    /// Decoded payloads for MAQ models, append-only so the returned `&[u8]`
    /// borrows stay valid for the reader's lifetime.
    maq_store: std::sync::Mutex<Vec<std::sync::Arc<Vec<u8>>>>,
    maq_index: std::sync::Mutex<std::collections::HashMap<String, usize>>,
}

/// One more file backing some of a model's tensors.
#[derive(Debug)]
struct Shard {
    path: String,
    mmap: Arc<Mmap>,
    data_offset: usize,
}

/// `--load-mode mlock|mmap+mlock` / `--mlock` (`INX_MLOCK=1`): map the file
/// once per process, lock it in RAM (llama.cpp `llama_mlock`), and hand the
/// same mapping to every later open of that path. A refused lock (usually
/// RLIMIT_MEMLOCK) is a warning, as in llama.cpp, not an error.
fn locked_map(path: &Path, file: &File) -> Result<Option<Arc<Mmap>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    if !matches!(std::env::var("INX_MLOCK").as_deref(), Ok("1")) { return Ok(None); }
    static LOCKED: OnceLock<Mutex<HashMap<std::path::PathBuf, Arc<Mmap>>>> = OnceLock::new();
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let mut g = LOCKED.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = g.get(&key) { return Ok(Some(m.clone())); }
    let m = Arc::new(unsafe { Mmap::map(file) }
        .map_err(|e| InfernixError::GgufParseError(format!("mmap failed: {e}")))?);
    #[cfg(unix)]
    {
        // SAFETY: the range is the live mapping we hold an Arc to.
        let rc = unsafe { libc::mlock(m.as_ptr() as *const libc::c_void, m.len()) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            eprintln!("warning: failed to mlock {} bytes of {}: {err}\n\
                       Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root, or LimitMEMLOCK= for a service).",
                      m.len(), path.display());
        } else {
            eprintln!("[load] mlock: {:.2} GB of {} locked in RAM", m.len() as f64 / 1e9, path.display());
        }
    }
    g.insert(key, m.clone());
    Ok(Some(m))
}

impl GgufReader {
    /// Open and parse a GGUF file.
    fn open_single(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| InfernixError::GgufParseError(
            format!("Cannot open {}: {}", path.display(), e)
        ))?;

        let mmap = match locked_map(path, &file)? {
            Some(m) => m,
            None => Arc::new(unsafe { Mmap::map(&file) }
                .map_err(|e| InfernixError::GgufParseError(format!("mmap failed: {e}")))?),
        };

        Self::from_mmap(path, mmap)
    }

    /// Parse a GGUF out of an already-mapped prefix. Split out of `open_single`
    /// so a MAQ archive's stored header region can be parsed by the same code.
    fn from_mmap(path: &Path, mmap: Arc<Mmap>) -> Result<Self> {
        let mut reader = std::io::Cursor::new(&mmap[..]);

        // Read header
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
        if &magic != GGUF_MAGIC {
            return Err(InfernixError::GgufParseError(format!(
                "Not a GGUF file: magic={:?}",
                magic
            )));
        }

        let version = read_u32(&mut reader)?;

        // GGUF v1 uses u32 for n_tensors/n_kv, v2+ uses u64
        let (n_tensors, n_kv) = if version == 1 {
            (read_u32(&mut reader)? as u64, read_u32(&mut reader)? as u64)
        } else {
            (read_u64(&mut reader)?, read_u64(&mut reader)?)
        };

        // Sanity check: metadata and tensor counts should be reasonable
        const MAX_METADATA_ENTRIES: u64 = 100_000;
        const MAX_TENSOR_COUNT: u64 = 100_000;

        if n_kv > MAX_METADATA_ENTRIES {
            return Err(InfernixError::GgufParseError(
                format!("GGUF metadata count too large: {} (version={}). File may be corrupted or use a newer GGUF version.", n_kv, version)
            ));
        }
        if n_tensors > MAX_TENSOR_COUNT {
            return Err(InfernixError::GgufParseError(
                format!("GGUF tensor count too large: {} (version={}). File may be corrupted or use a newer GGUF version.", n_tensors, version)
            ));
        }

        tracing::info!("GGUF v{}: {} tensors, {} metadata entries", version, n_tensors, n_kv);

        // Read metadata (skip corrupted entries gracefully)
        let mut metadata = HashMap::new();
        for i in 0..n_kv {
            let pos = reader.position();
            let key = match read_string(&mut reader) {
                Ok(k) => k,
                Err(e) => {
                    tracing::warn!("Failed to read metadata key {} at pos {}: {}", i, pos, e);
                    break;
                }
            };
            let vtype = read_u32(&mut reader)?;
            tracing::debug!("metadata[{}]: key='{}' type={} pos={}", i, key, vtype, reader.position());
            match read_metadata_value(&mut reader, vtype) {
                Ok(value) => { metadata.insert(key, value); }
                Err(e) => {
                    tracing::warn!("Skipping corrupted metadata entry {} (key='{}', type={}): {}", i, key, vtype, e);
                    break;
                }
            }
        }

        // Read tensor info
        let mut tensors = HashMap::new();
        for _ in 0..n_tensors {
            let name = read_string(&mut reader)?;
            let n_dims = read_u32(&mut reader)? as usize;
            let mut shape = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                shape.push(read_u64(&mut reader)? as usize);
            }
            let ggml_dtype = read_u32(&mut reader)?;
            let offset = read_u64(&mut reader)?;

            let dtype = ggml_to_dtype(ggml_dtype)
                .ok_or_else(|| InfernixError::GgufParseError(
                    format!("Unknown GGML dtype: {ggml_dtype}")
                ))?;

            let n_elements: usize = shape.iter().product();
            let n_bytes = tensor_byte_size(ggml_dtype, n_elements)
                .ok_or_else(|| InfernixError::GgufParseError(
                    format!("Tensor '{}': unsupported dtype {} or size overflow", name, ggml_dtype)
                ))?;

            tensors.insert(name, TensorInfo {
                name: String::new(), // filled below
                shape,
                dtype,
                offset,
                n_elements,
                n_bytes,
                file: 0,
            });
        }

        // Tensor data starts at the next multiple of `general.alignment`
        // (default 32).
        let pos = reader.position() as usize;
        let align = metadata.get("general.alignment").and_then(|v| v.as_usize()).filter(|a| a.is_power_of_two()).unwrap_or(32);
        let data_offset = (pos + align - 1) & !(align - 1);

        // Fix tensor names
        let mut named_tensors = HashMap::new();
        for (name, mut info) in tensors {
            info.name = name.clone();
            named_tensors.insert(name, info);
        }

        Ok(Self {
            path: path.to_string_lossy().to_string(),
            version,
            n_tensors,
            n_kv,
            metadata,
            tensors: named_tensors,
            mmap,
            data_offset,
            extra: Vec::new(),
            maq: None,
            maq_parts: Vec::new(),
            maq_store: std::sync::Mutex::new(Vec::new()),
            maq_index: std::sync::Mutex::new(std::collections::HashMap::new()),
        })
    }


    /// Open a GGUF. A split model (`split.count` > 1, llama.cpp gguf-split)
    /// is opened from any of its shards: all shards are mapped and their
    /// tensors merged; metadata comes from the first shard.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        if p.extension().and_then(|e| e.to_str()) == Some("maq") {
            return Self::open_maq(p);
        }
        let mut g = Self::open_split(path.as_ref())?;
        g.attach_mtp_sidecar()?;
        g.attach_overlay()?;
        Ok(g)
    }


/// Sibling `.maq` parts of `path`, ordered. A shard-by-shard archive is named
/// exactly like the GGUF shards it came from
/// (`model-00001-of-00003.maq` ... `model-00003-of-00003.maq`), so the parts
/// are discoverable from any one of them.
    fn maq_part_paths(path: &Path) -> Vec<std::path::PathBuf> {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let toks: Vec<&str> = stem.split('-').collect();
    if let Some(pos) = toks.iter().position(|t| *t == "of") {
        if pos > 0 && pos + 1 < toks.len() {
            let n: usize = toks[pos + 1].parse().unwrap_or(0);
            let idx = toks[pos - 1];
            let five = idx.len() == 5 && idx.bytes().all(|b| b.is_ascii_digit());
            if n > 1 && five {
                let prefix = toks[..pos - 1].join("-");
                let dir = path.parent().unwrap_or(Path::new("."));
                let parts: Vec<std::path::PathBuf> = (1..=n)
                    .map(|i| dir.join(format!("{prefix}-{i:05}-of-{n:05}.maq")))
                    .filter(|p| p.exists())
                    .collect();
                if !parts.is_empty() {
                    return parts;
                }
            }
        }
    }
    vec![path.to_path_buf()]
}

    /// Open a **7z-MAQ archive as the model file**.
    ///
    /// The archive stores the source GGUF's header region verbatim, so the
    /// metadata, tensor directory and quantization layout parse exactly as they
    /// do from a GGUF — but the weights are blocks in the archive, decoded only
    /// when a layer asks for them. The archive is read with `O_DIRECT` and its
    /// decoded-block cache is the model's RAM tier (`INX_MAQ_CACHE_MB`).
    pub fn open_maq(path: &Path) -> Result<Self> {
        let cache_mb = std::env::var("INX_MAQ_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        // A model archived shard-by-shard (`maq convert --part`) is a set of
        // sibling `.maq` parts. They are opened together and merged exactly the
        // way GGUF shards are, so the model file is still "one model" to every
        // caller — the parts only exist because the payload does not fit on one
        // filesystem at once.
        let parts = Self::maq_part_paths(path);
        let mut g: Option<Self> = None;
        let mut archives: Vec<std::sync::Arc<infernix_maq::MaqArchive<std::fs::File>>> = Vec::new();
        for (idx, part) in parts.iter().enumerate() {
            let archive = infernix_maq::MaqArchive::open_direct(&part.to_string_lossy(), cache_mb)
                .map_err(|e| InfernixError::GgufParseError(format!("MAQ open {}: {e}", part.display())))?;
            let header = archive.model_header()
                .map_err(|e| InfernixError::GgufParseError(format!("MAQ header {}: {e}", part.display())))?;
            // The header region is a plain GGUF prefix, so build an anonymous
            // read-only mapping of it and let the normal parser read it.
            let mut anon = memmap2::MmapMut::map_anon(header.len().max(1))
                .map_err(|e| InfernixError::GgufParseError(format!("MAQ header mmap: {e}")))?;
            anon[..header.len()].copy_from_slice(&header);
            let map = anon.make_read_only()
                .map_err(|e| InfernixError::GgufParseError(format!("MAQ header mmap: {e}")))?;
            let mut r = Self::from_mmap(part, std::sync::Arc::new(map))?;
            r.path = part.to_string_lossy().to_string();
            archives.push(std::sync::Arc::new(archive));
            match g.as_mut() {
                None => g = Some(r),
                Some(g0) => {
                    // `file` indexes the part here: 0 is the primary archive,
                    // `k` is `maq_parts[k - 1]`.
                    for (name, mut info) in std::mem::take(&mut r.tensors) {
                        info.file = idx;
                        g0.tensors.insert(name, info);
                    }
                    g0.n_tensors = g0.tensors.len() as u64;
                }
            }
        }
        let mut g = g.ok_or_else(|| InfernixError::GgufParseError(format!(
            "MAQ open {}: no parts found", path.display())))?;
        g.maq = Some(archives[0].clone());
        g.maq_parts = archives[1..].to_vec();
        Ok(g)
    }

    /// The archive that holds `name`, following the part list. A single-file
    /// archive always answers with itself.
    pub fn maq_archive_for(&self, name: &str) -> Option<&std::sync::Arc<infernix_maq::MaqArchive<std::fs::File>>> {
        let primary = self.maq.as_ref()?;
        if primary.tensor(name).is_some() {
            return self.maq.as_ref();
        }
        self.maq_parts.iter().find(|a| a.tensor(name).is_some())
    }

    /// Is this model backed by a MAQ archive?
    pub fn is_maq(&self) -> bool {
        self.maq.is_some()
    }

    /// The archive, for callers that want to read individual blocks (one expert,
    /// one slab) instead of whole tensors.
    pub fn maq_archive(&self) -> Option<&std::sync::Arc<infernix_maq::MaqArchive<std::fs::File>>> {
        self.maq.as_ref()
    }

    /// Decode a whole tensor from the archive (all its blocks) and pin it.
    fn maq_tensor_bytes(&self, name: &str) -> std::result::Result<&[u8], String> {
        let a = self.maq_archive_for(name).ok_or_else(|| format!("{name}: no archive holds it"))?;
        let idx = {
            let mut index = self.maq_index.lock().unwrap();
            match index.get(name) {
                Some(&i) => i,
                None => {
                    if a.tensor(name).is_none() {
                        return Err(format!("tensor missing from the archive"));
                    }
                    let bytes = a.read_tensor(name).map_err(|e| e.to_string())?;
                    let mut store = self.maq_store.lock().unwrap();
                    store.push(std::sync::Arc::new(bytes));
                    let i = store.len() - 1;
                    index.insert(name.to_string(), i);
                    i
                }
            }
        };
        // SAFETY: `maq_store` is append-only for the reader's lifetime, so the
        // `Vec<u8>` behind this Arc is never moved or dropped while `self` is
        // alive; cloning the Arc first keeps the allocation reachable even if
        // the store's Vec reallocates.
        let arc = self.maq_store.lock().unwrap()[idx].clone();
        Ok(unsafe { std::slice::from_raw_parts(arc.as_ptr(), arc.len()) })
    }

    /// Separate MTP head (Unsloth ships the NextN layer of its smaller quants
    /// as `MTP/mtp-<model>-Q4_0.gguf`): `--mtp-model PATH` (`INX_MTP_MODEL`),
    /// or, when MTP drafting is requested and this file declares NextN layers
    /// without carrying their tensors, a `mtp-*.gguf` in `MTP/` beside it.
    fn attach_mtp_sidecar(&mut self) -> Result<()> {
        let arch = self.architecture().to_string();
        let explicit = std::env::var("INX_MTP_MODEL").ok().filter(|s| !s.is_empty());
        let wants = std::env::var("INFERNIX_SPEC_TYPE").map_or(false, |t| t.split(',').any(|x| x.trim() == "draft-mtp"))
            || std::env::var("INX_MTP_SHARED").map_or(false, |v| !matches!(v.as_str(), "" | "0" | "false"));
        let nextn = self.get_usize(&format!("{arch}.nextn_predict_layers")).unwrap_or(0);
        let has = self.tensors.keys().any(|k| k.contains(".nextn."));
        let path = match explicit {
            Some(p) => Some(std::path::PathBuf::from(p)),
            None if wants && nextn > 0 && !has => {
                let dir = Path::new(&self.path).parent().unwrap_or(Path::new(".")).to_path_buf();
                [dir.join("MTP"), dir.clone()].into_iter().filter_map(|d| std::fs::read_dir(d).ok())
                    .flat_map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()))
                    .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("mtp-") && n.ends_with(".gguf")))
                    .min()
            }
            None => None,
        };
        if let Some(p) = path {
            let n = self.merge_sidecar(&p)?;
            tracing::info!("MTP sidecar {}: {n} tensors merged", p.display());
            eprintln!("[mtp] NextN layer from {} ({n} tensors)", p.display());
        }
        Ok(())
    }

    /// `open` without sidecars: one file, or every shard of a split model.
    fn open_split(path: &Path) -> Result<Self> {
        let first = Self::open_single(path)?;
        let count = first.get_usize("split.count").unwrap_or(1);
        if count <= 1 { return Ok(first); }
        // `<prefix>-00001-of-00003.gguf`
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let Some(dash) = name.rfind("-of-").and_then(|i| name[..i].rfind('-')) else {
            return Err(InfernixError::GgufParseError(format!(
                "{name}: split.count={count} but the name is not <model>-NNNNN-of-NNNNN.gguf")));
        };
        let prefix = &name[..dash];
        let dir = path.parent().unwrap_or(Path::new("."));
        let shard_path = |i: usize| dir.join(format!("{prefix}-{:05}-of-{:05}.gguf", i, count));
        // Fast path: the canonical llama.cpp name. Only taken when EVERY
        // sibling of the strict pattern exists, so a half-matching set (see
        // below) cannot half-load and then look like a corrupt model.
        let strict: Vec<std::path::PathBuf> = (1..=count).map(shard_path).collect();
        let strict_ok = strict.iter().all(|p| p.exists());
        let mut parts: Vec<(usize, Self)> = Vec::with_capacity(count);
        // `split.no` is 0-based (gguf-split writes 0..count-1); `parts` keys on
        // it so the assembly order is the file order regardless of names.
        let first_no = first.get_usize("split.no").unwrap_or(0);
        if strict_ok {
            for (i, p) in strict.iter().enumerate() {
                let no = i;
                if no == first_no { continue; }
                let m = Self::open_single(p)?;
                parts.push((no, m));
            }
        } else {
            // Fallback: the shard's own `split.no` is the identity, the FILE
            // NAME is not. `gguf-split` is the common writer but re-quants and
            // re-uploads do not always keep its naming, and a set can be right
            // in every byte and still fail to load because shard 1 carries a
            // stray `-Fast` (measured: `…-UD-IQ2_XS-Fast-00001-of-00003.gguf`
            // beside `…-UD-IQ2_XS-00002-of-00003.gguf`, so the derived prefix
            // asked for a `…-Fast-00002` that never existed and the model
            // "could not be opened"). Scan the directory and key on the
            // metadata: same split.count, no already seen, none missing.
            let mut found = vec![false; count];
            for entry in std::fs::read_dir(dir).map_err(|e| InfernixError::GgufParseError(
                format!("split GGUF: cannot scan {}: {e}", dir.display())))? {
                let ep = entry.map_err(|e| InfernixError::GgufParseError(format!(
                    "{name}: directory entry: {e}")))?.path();
                if !ep.is_file() || ep.extension().and_then(|e| e.to_str()) != Some("gguf") { continue; }
                // mmap-only open: the metadata is read, the weights are not.
                let Ok(m) = Self::open_single(&ep) else { continue };
                if m.get_usize("split.count").unwrap_or(1) != count { continue; }
                let no = match m.get_usize("split.no") { Some(n) if n < count => n, _ => continue };
                if found[no] { continue; }
                found[no] = true;
                if no == first_no { continue; }
                parts.push((no, m));
            }
            if let Some(missing) = (0..count).find(|&i| !found[i]) {
                return Err(InfernixError::GgufParseError(format!(
                    "split GGUF: shard {} of {count} (split.no={missing}) not found in {} \
                     (matched {} files by split.no, not by file name)",
                    missing + 1, dir.display(), found.iter().filter(|&&f| f).count())));
            }
        }
        parts.sort_by_key(|(no, _)| *no);
        let mut main = first;
        for (_, m) in parts { main.add_file(m, true); }
        let want = main.get_usize("split.tensors.count").unwrap_or(main.tensors.len());
        if main.tensors.len() != want {
            return Err(InfernixError::GgufParseError(format!(
                "split GGUF: {} tensors across {count} shards, header says {want}", main.tensors.len())));
        }
        tracing::info!("GGUF split into {count} files: {} tensors", main.tensors.len());
        Ok(main)
    }

    /// Merge another GGUF's tensors into this model (e.g. Unsloth's separate
    /// `MTP/mtp-<model>.gguf`, which holds only the NextN layer). Tensors
    /// already present are kept; returns how many were added.
    pub fn merge_sidecar(&mut self, path: impl AsRef<Path>) -> Result<usize> {
        let other = Self::open_split(path.as_ref())?;
        if other.architecture() != self.architecture() {
            return Err(InfernixError::GgufParseError(format!(
                "{}: architecture {} does not match the model's {}",
                path.as_ref().display(), other.architecture(), self.architecture())));
        }
        let arch = self.architecture().to_string();
        let block_key = format!("{arch}.block_count");
        let nextn_key = format!("{arch}.nextn_predict_layers");
        let has_nextn = other.tensors.keys().any(|name| name.ends_with(".nextn.eh_proj.weight"));
        let nextn_layers = other.get_usize(&nextn_key).unwrap_or(0);
        let sidecar_blocks = other.get_usize(&block_key).unwrap_or(0);
        let added = self.add_file(other, false);
        if has_nextn && nextn_layers > 0 {
            let current_blocks = self.get_usize(&block_key).unwrap_or(0);
            let required_blocks = self.tensors.keys().filter_map(|name| {
                let rest = name.strip_prefix("blk.")?;
                let (index, _) = rest.split_once('.')?;
                index.parse::<usize>().ok().map(|i| i + 1)
            }).max().unwrap_or(0);
            let count = current_blocks.max(sidecar_blocks).max(required_blocks);
            if count > current_blocks {
                let value = match self.metadata.get(&block_key) {
                    Some(MetadataValue::Uint64(_)) => MetadataValue::Uint64(count as u64),
                    _ => MetadataValue::Uint32(count as u32),
                };
                self.metadata.insert(block_key, value);
            }
        }
        Ok(added)
    }

    /// Merge a GGUF overlay (`INX_OVERLAY`) whose tensors **replace** the
    /// model's own. Used by `requant`, which re-encodes expert slabs at a lower
    /// bit width: the original pack stays untouched and only the requantized
    /// tensors live in the overlay, so the lossy step is one file you can
    /// delete to get the exact original model back.
    fn attach_overlay(&mut self) -> Result<()> {
        let Ok(path) = std::env::var("INX_OVERLAY") else { return Ok(()) };
        if path.is_empty() {
            return Ok(());
        }
        let n = self.merge_sidecar_override(&path)?;
        eprintln!("[overlay] {path}: {n} tensors replaced");
        Ok(())
    }

    /// Like [`Self::merge_sidecar`], but a tensor already present in this
    /// reader is *replaced* (its dtype and payload may differ) instead of
    /// skipped. Returns how many tensors were replaced.
    pub fn merge_sidecar_override(&mut self, path: impl AsRef<Path>) -> Result<usize> {
        let other = Self::open_split(path.as_ref())?;
        if other.architecture() != self.architecture() {
            return Err(InfernixError::GgufParseError(format!(
                "{}: architecture {} does not match the model's {}",
                path.as_ref().display(), other.architecture(), self.architecture())));
        }
        let base = self.extra.len() + 1;
        let GgufReader { path, mmap, data_offset, tensors, extra, .. } = other;
        self.extra.push(Shard { path, mmap, data_offset });
        self.extra.extend(extra);
        let mut replaced = 0;
        for (name, mut info) in tensors {
            info.file += base;
            if self.tensors.insert(name, info).is_some() {
                replaced += 1;
            }
        }
        self.n_tensors = self.tensors.len() as u64;
        Ok(replaced)
    }

    /// Take `other`'s tensors (and, for a sidecar, metadata keys this file
    /// lacks) with their data in `other`'s file(s). Returns tensors added.
    fn add_file(&mut self, other: GgufReader, shard: bool) -> usize {
        let base = self.extra.len() + 1;
        let GgufReader { path, mmap, data_offset, tensors, extra, metadata, .. } = other;
        self.extra.push(Shard { path, mmap, data_offset });
        self.extra.extend(extra);
        if !shard {
            for (k, v) in metadata { self.metadata.entry(k).or_insert(v); }
        }
        let mut added = 0;
        for (name, mut info) in tensors {
            if self.tensors.contains_key(&name) { continue; }
            info.file += base;
            self.tensors.insert(name, info);
            added += 1;
        }
        self.n_tensors = self.tensors.len() as u64;
        added
    }

    /// (mapping, data offset, path) of file `f`.
    /// Path of the shard file that holds `name`'s payload, and the absolute
    /// byte offset of that payload inside the file.
    ///
    /// The PLE row cache reads the 28.8 GB n-gram table with `O_DIRECT` and
    /// needs both; `tensor_map` only returns the mapping.
    pub fn tensor_file_offset(&self, name: &str) -> Result<(String, u64)> {
        let info = self.tensors.get(name)
            .ok_or_else(|| InfernixError::GgufParseError(format!("Tensor not found: {name}")))?;
        let (_, off, path) = self.file(info.file);
        Ok((path.to_string(), (off + info.offset as usize) as u64))
    }

    fn file(&self, f: usize) -> (&Arc<Mmap>, usize, &str) {
        if f == 0 { (&self.mmap, self.data_offset, &self.path) }
        else { let s = &self.extra[f - 1]; (&s.mmap, s.data_offset, &s.path) }
    }

    /// Get a metadata string value.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    /// Get a metadata usize value.
    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(|v| v.as_usize())
    }

    /// Get a metadata f32 value.
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    /// Get a metadata array as `Vec<i32>`. Accepts any integer element type
    /// (Uint8/Int8/…/Int64) and truncates to i32. Returns `None` if the key
    /// is missing OR the value isn't an Array. Used by qwen35moe for
    /// `rope.dimension_sections` (a length-4 array) and by hybrid arches for
    /// `attention.recurrent_layers` (per-layer boolean-as-int mask).
    pub fn get_array_i32(&self, key: &str) -> Option<Vec<i32>> {
        match self.metadata.get(key)? {
            MetadataValue::Array(arr) => {
                let out: Vec<i32> = arr.iter().filter_map(|v| match v {
                    MetadataValue::Uint8(x)  => Some(*x as i32),
                    MetadataValue::Int8(x)   => Some(*x as i32),
                    MetadataValue::Uint16(x) => Some(*x as i32),
                    MetadataValue::Int16(x)  => Some(*x as i32),
                    MetadataValue::Uint32(x) => Some(*x as i32),
                    MetadataValue::Int32(x)  => Some(*x),
                    MetadataValue::Uint64(x) => Some(*x as i32),
                    MetadataValue::Int64(x)  => Some(*x as i32),
                    MetadataValue::Bool(b)   => Some(if *b { 1 } else { 0 }),
                    _ => None,
                }).collect();
                Some(out)
            }
            _ => None,
        }
    }

    /// Get raw tensor bytes (mmap'd, zero-copy).
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        if self.maq.is_some() {
            return self.maq_tensor_bytes(name)
                .map_err(|e| InfernixError::GgufParseError(format!("MAQ {name}: {e}")));
        }
        let info = self.tensors.get(name)
            .ok_or_else(|| InfernixError::GgufParseError(format!("Tensor not found: {name}")))?;
        let (map, off, _) = self.file(info.file);
        let start = off + info.offset as usize;
        let end = start + info.n_bytes;
        if end > map.len() {
            return Err(InfernixError::GgufParseError(
                format!("Tensor {name} extends beyond file")
            ));
        }
        Ok(&map[start..end])
    }

    /// Byte range in the mmap for a tensor: `Ok((start, end))`.
    /// Same math as `tensor_bytes` but exposes the raw offsets so callers can
    /// slice the shared mmap themselves (used by the GPU loader's zero-copy
    /// `HostBytes::Mapped` variant).
    pub fn tensor_range(&self, name: &str) -> Result<(usize, usize)> {
        self.tensor_map(name).map(|(_, s, e)| (s, e))
    }

    /// The GGUF file holding a tensor (its shard path). The payload starts at
    /// `start` from [`Self::tensor_map`]; `(path, start)` is enough to re-open
    /// the file and `O_DIRECT`-read a slab in it.
    pub fn tensor_file_path(&self, name: &str) -> Result<String> {
        let info = self.tensors.get(name)
            .ok_or_else(|| InfernixError::GgufParseError(format!("Tensor not found: {name}")))?;
        let (_, _, path) = self.file(info.file);
        Ok(path.to_string())
    }

    /// Offset of the data section (where tensor payloads start) in the file.
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// The bytes of the file that precede every tensor payload: magic, metadata
    /// KV, tensor infos, alignment padding. Everything a lossless container has
    /// to keep verbatim in order to rebuild the file.
    pub fn header_region(&self) -> Vec<u8> {
        let first = self.tensors.values().map(|t| t.offset as usize).min().unwrap_or(0);
        let want = self.data_offset + first;
        let have = self.mmap.len().min(want);
        let mut v = self.mmap[..have].to_vec();
        // Split packs can map a few bytes less than the data section start; GGUF
        // alignment padding is zeros, so pad rather than return a short region.
        v.resize(want, 0);
        v
    }

    /// The raw header region of file `f` (0 = the opened file, `k` = shard
    /// `k`), i.e. magic + metadata + that file's tensor infos + alignment. Used
    /// to archive a split pack one shard at a time: each part keeps its own
    /// header, so it declares exactly the tensors it holds.
    pub fn file_header_region(&self, f: usize) -> Vec<u8> {
        let (map, data_offset, _) = self.file(f);
        let first = self.tensors.values().filter(|t| t.file == f)
            .map(|t| t.offset as usize).min().unwrap_or(0);
        let want = data_offset + first;
        let have = map.len().min(want);
        let mut v = map[..have].to_vec();
        v.resize(want, 0);
        v
    }

    /// How many physical files (the opened one plus shards) this model spans.
    pub fn n_files(&self) -> usize { 1 + self.extra.len() }

    /// Tensors held by file `f`, with their payload offsets.
    pub fn tensors_of_file(&self, f: usize) -> Vec<(String, Vec<usize>, u64, u64)> {
        let mut v: Vec<(String, Vec<usize>, u64, u64)> = self.tensors.iter()
            .filter(|(_, t)| t.file == f)
            .map(|(n, t)| (n.clone(), t.shape.clone(), t.offset as u64, t.n_bytes as u64))
            .collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    /// The mapping holding a tensor (shared handle, keeps it alive after the
    /// reader is dropped) and its byte range in that mapping.
    pub fn tensor_map(&self, name: &str) -> Result<(Arc<Mmap>, usize, usize)> {
        if self.maq.is_some() {
            return Err(InfernixError::GgufParseError(format!(
                "{name}: a MAQ model has no tensor mapping; read blocks via maq_archive()"
            )));
        }
        let info = self.tensors.get(name)
            .ok_or_else(|| InfernixError::GgufParseError(format!("Tensor not found: {name}")))?;
        let (map, off, _) = self.file(info.file);
        let start = off + info.offset as usize;
        let end = start + info.n_bytes;
        if end > map.len() {
            return Err(InfernixError::GgufParseError(
                format!("Tensor {name} extends beyond file")
            ));
        }
        Ok((Arc::clone(map), start, end))
    }

    /// Shared handle to the first file's mmap. Cheap `Arc::clone`. Use
    /// `tensor_map` for a tensor: in a split model it may live in another file.
    pub fn mmap_arc(&self) -> Arc<Mmap> {
        Arc::clone(&self.mmap)
    }

    /// Owned copy of a tensor's raw bytes (`--no-mmap`), after which the file
    /// range is dropped from the page cache so RAM holds one copy, not two.
    pub fn tensor_bytes_owned_release(&self, name: &str) -> Result<Vec<u8>> {
        let bytes = self.tensor_bytes(name)?;
        let owned = bytes.to_vec();
        let (map, _, fpath) = self.file(self.tensors[name].file);
        // The copy leaves the file's pages in the page cache next to the owned
        // Vec. MemAvailable counts them as free, but under pressure the kernel
        // swapped the fresh anonymous copies out instead (Ornith --no-mmap:
        // 7.8 GB of swap gone at 14 GB MemAvailable). Drop them now.
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let off = bytes.as_ptr() as usize - map.as_ptr() as usize;
            if let Ok(f) = std::fs::File::open(fpath) {
                // SAFETY: advisory call on a valid fd over a range of this file.
                unsafe {
                    libc::posix_fadvise(f.as_raw_fd(), off as libc::off_t, bytes.len() as libc::off_t,
                                        libc::POSIX_FADV_DONTNEED);
                }
            }
        }
        Ok(owned)
    }

    /// Drop a tensor's file pages from this process and the page cache after
    /// it has been converted into an owned buffer (e.g. requantized), so the
    /// source bytes are not left resident next to the converted copy.
    pub fn release_tensor_pages(&self, name: &str) {
        #[cfg(unix)]
        if let Ok((map, start, end)) = self.tensor_map(name) {
            let fpath = self.file(self.tensors[name].file).2;
            let page = 4096usize;
            let s = start / page * page;
            let len = end - s;
            // SAFETY: advisory calls on a range inside this read-only private
            // mapping / its file; touched pages are re-read from the file.
            unsafe {
                libc::madvise(map.as_ptr().add(s) as *mut libc::c_void, len, libc::MADV_DONTNEED);
            }
            use std::os::unix::io::AsRawFd;
            if let Ok(f) = std::fs::File::open(fpath) {
                unsafe { libc::posix_fadvise(f.as_raw_fd(), s as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED); }
            }
        }
    }

    /// Load a tensor as f32 (dequantized if needed).
    /// Uses checked arithmetic to prevent capacity overflow on large tensors.
    pub fn load_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensors.get(name)
            .ok_or_else(|| InfernixError::GgufParseError(format!("Tensor not found: {name}")))?
            .clone();
        let raw = self.tensor_bytes(name)?;

        // Check that raw buffer has enough data for this tensor
        if raw.len() < info.n_bytes {
            return Err(InfernixError::GgufParseError(
                format!("Tensor '{}': expected {} bytes, got {} bytes in file", name, info.n_bytes, raw.len())
            ));
        }

        use infernix_tensor::cpu::CpuStorage;

        let storage = match info.dtype {
            DType::F32 => {
                // Use checked allocation
                let mut v = Vec::new();
                v.try_reserve(info.n_elements)
                    .map_err(|_| InfernixError::GgufParseError(
                        format!("Tensor '{}': failed to allocate {} f32 elements ({} MB)",
                            name, info.n_elements, info.n_elements * 4 / 1024 / 1024)
                    ))?;
                v.resize(info.n_elements, 0.0f32);
                for i in 0..info.n_elements {
                    let byte_offset = i.checked_mul(4)
                        .ok_or_else(|| InfernixError::GgufParseError(
                            format!("Tensor '{}': byte offset overflow at element {}", name, i)
                        ))?;
                    if byte_offset + 4 > raw.len() {
                        return Err(InfernixError::GgufParseError(
                            format!("Tensor '{}': data truncated at element {}", name, i)
                        ));
                    }
                    v[i] = f32::from_le_bytes([
                        raw[byte_offset], raw[byte_offset + 1], raw[byte_offset + 2], raw[byte_offset + 3]
                    ]);
                }
                CpuStorage::from_vec(v)
            }
            DType::F16 => CpuStorage::from_f16_bytes(raw),
            DType::Bf16 => CpuStorage::from_bf16_bytes(raw),
            DType::Q8_1 => CpuStorage::from_q8_1(raw, info.n_elements),
            DType::Q8_K => CpuStorage::from_q8_k(raw, info.n_elements),
            // Every other block format goes through the exact per-format decoder
            // (checked against gguf-py); IQ2_XXS/XS/S and IQ3_XXS/S used to share
            // one approximate decoder per family.
            d if infernix_tensor::ggml_quant::QFmt::from_dtype(d).is_some() => {
                let fmt = infernix_tensor::ggml_quant::QFmt::from_dtype(d).unwrap();
                return Ok(infernix_tensor::ggml_quant::decode(fmt, raw, info.n_elements));
            }
            _ => {
                return Err(InfernixError::GgufParseError(
                    format!("Unsupported dtype for tensor {name}: {:?}", info.dtype)
                ));
            }
        };

        Ok(storage.as_slice().to_vec())
    }

    /// Get all tensor names.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(|s| s.as_str()).collect()
    }

    /// Check if a tensor exists.
    pub fn tensor_exists(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Get the DType of a tensor.
    pub fn tensor_dtype(&self, name: &str) -> Option<DType> {
        self.tensors.get(name).map(|t| t.dtype)
    }

    /// Get architecture string from metadata.
    pub fn architecture(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("unknown")
    }

    /// Get context length from metadata.
    pub fn context_length(&self) -> usize {
        // Try architecture-specific key first
        let arch = self.architecture();
        self.get_usize(&format!("{arch}.context_length"))
            .or_else(|| self.get_usize("general.context_length"))
            .unwrap_or(4096)
    }

    /// Get vocab size from metadata or tensor shape.
    pub fn vocab_size(&self) -> usize {
        // First try to derive from actual tensor shape
        let arch = self.architecture();
        let embed_name = format!("{arch}.token_embd.weight");
        let embed_name_alt = "token_embd.weight";
        if let Some(info) = self.tensors.get(&embed_name).or_else(|| self.tensors.get(embed_name_alt)) {
            if info.shape.len() >= 2 {
                // GGUF stores token_embd as [hidden_size, vocab_size] (transposed)
                return info.shape[1];
            }
        }
        // Fallback to metadata
        self.get_usize(&format!("{arch}.vocab_size"))
            .or_else(|| self.get_usize("general.vocab_size"))
            .or_else(|| {
                if let Some(MetadataValue::Array(arr)) = self.metadata.get("tokenizer.ggml.tokens") {
                    Some(arr.len())
                } else {
                    None
                }
            })
            .unwrap_or(32000)
    }

    /// Read the EOS token ID from GGUF metadata.
    /// Tries "tokenizer.ggml.eos_token_id" then "tokenizer.ggml.eos_id".
    pub fn eos_token_id(&self) -> u32 {
        self.get_usize("tokenizer.ggml.eos_token_id")
            .or_else(|| self.get_usize("tokenizer.ggml.eos_id"))
            .map(|v| v as u32)
            .unwrap_or(2) // Default to </s>
    }

    /// Read the BOS token ID from GGUF metadata.
    pub fn bos_token_id(&self) -> u32 {
        self.get_usize("tokenizer.ggml.bos_token_id")
            .map(|v| v as u32)
            .unwrap_or(1) // Default to <s>
    }

    /// Embedded Jinja chat template (`tokenizer.chat_template`), if present.
    /// Some GGUFs store multiple named templates under
    /// `tokenizer.chat_template.<name>`; the unnamed default is preferred.
    pub fn chat_template(&self) -> Option<&str> {
        self.get_str("tokenizer.chat_template")
            .or_else(|| self.get_str("tokenizer.chat_template.default"))
    }

    /// Look up a token's literal text by id from `tokenizer.ggml.tokens`.
    pub fn token_text(&self, id: u32) -> Option<String> {
        if let Some(MetadataValue::Array(arr)) = self.metadata.get("tokenizer.ggml.tokens") {
            arr.get(id as usize).and_then(|v| v.as_str()).map(|s| s.to_string())
        } else {
            None
        }
    }

    /// Tokenizer model family (`tokenizer.ggml.model`), e.g. "gpt2", "llama", "bert".
    pub fn tokenizer_model(&self) -> Option<&str> {
        self.get_str("tokenizer.ggml.model")
    }

    /// Pre-tokenizer regex variant name (`tokenizer.ggml.pre`), e.g. "qwen2", "llama-bpe".
    pub fn tokenizer_pre(&self) -> Option<&str> {
        self.get_str("tokenizer.ggml.pre")
    }

    /// Full vocabulary as a Vec indexed by token id (`tokenizer.ggml.tokens`).
    pub fn tokens(&self) -> Option<Vec<String>> {
        if let Some(MetadataValue::Array(arr)) = self.metadata.get("tokenizer.ggml.tokens") {
            Some(arr.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
        } else {
            None
        }
    }

    /// BPE merge rules as space-joined pairs (`tokenizer.ggml.merges`), e.g. "Ġ Ġ".
    pub fn merges(&self) -> Option<Vec<String>> {
        if let Some(MetadataValue::Array(arr)) = self.metadata.get("tokenizer.ggml.merges") {
            Some(arr.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
        } else {
            None
        }
    }

    /// Per-token type codes (`tokenizer.ggml.token_type`):
    /// NORMAL=1, UNKNOWN=2, CONTROL=3, USER_DEFINED=4, UNUSED=5, BYTE=6.
    pub fn token_types(&self) -> Option<Vec<i32>> {
        if let Some(MetadataValue::Array(arr)) = self.metadata.get("tokenizer.ggml.token_type") {
            Some(arr.iter().map(|v| v.as_usize().unwrap_or(1) as i32).collect())
        } else {
            None
        }
    }

    /// Per-token SPM merge scores (`tokenizer.ggml.scores`). Llama-family GGUFs
    /// (SentencePiece) ship this array; higher score = earlier merge in the BPE
    /// priority queue. Returns `None` for non-SPM vocabs.
    pub fn scores(&self) -> Option<Vec<f32>> {
        if let Some(MetadataValue::Array(arr)) = self.metadata.get("tokenizer.ggml.scores") {
            Some(arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
        } else {
            None
        }
    }

    /// BOS token id only if the GGUF explicitly declares one (no default).
    pub fn bos_token_id_opt(&self) -> Option<u32> {
        self.get_usize("tokenizer.ggml.bos_token_id").map(|v| v as u32)
    }

    /// EOS token id only if the GGUF explicitly declares one (no default).
    pub fn eos_token_id_opt(&self) -> Option<u32> {
        self.get_usize("tokenizer.ggml.eos_token_id")
            .or_else(|| self.get_usize("tokenizer.ggml.eos_id"))
            .map(|v| v as u32)
    }

    /// BOS token string (for the chat-template `bos_token` variable).
    pub fn bos_token_str(&self) -> Option<String> { self.token_text(self.bos_token_id()) }

    /// EOS token string (for the chat-template `eos_token` variable).
    pub fn eos_token_str(&self) -> Option<String> { self.token_text(self.eos_token_id()) }
}

impl std::fmt::Debug for GgufReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufReader")
            .field("path", &self.path)
            .field("version", &self.version)
            .field("n_tensors", &self.n_tensors)
            .field("n_kv", &self.n_kv)
            .field("architecture", &self.architecture())
            .finish()
    }
}

// ── Helper functions ─────────────────────────────────────────────────────

fn read_u32(reader: &mut impl Read) -> Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(reader: &mut impl Read) -> Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
    Ok(u64::from_le_bytes(buf))
}

fn read_f32(reader: &mut impl Read) -> Result<f32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
    Ok(f32::from_le_bytes(buf))
}

fn read_f64(reader: &mut impl Read) -> Result<f64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
    Ok(f64::from_le_bytes(buf))
}

fn read_string(reader: &mut impl Read) -> Result<String> {
    // GGUF uses u64 for string length
    let len = read_u64(reader)? as usize;

    // Sanity check: string length should be reasonable
    const MAX_STRING_LEN: usize = 1_000_000;
    if len > MAX_STRING_LEN {
        return Err(InfernixError::GgufParseError(
            format!("GGUF string length {} exceeds maximum {}", len, MAX_STRING_LEN)
        ));
    }

    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
    String::from_utf8(buf).map_err(|e| InfernixError::GgufParseError(format!("Invalid UTF-8: {e}")))
}

fn read_metadata_value(reader: &mut impl Read, vtype: u32) -> Result<MetadataValue> {
    match vtype {
        GGUF_TYPE_UINT8 => {
            let mut buf = [0u8; 1];
            reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
            Ok(MetadataValue::Uint8(buf[0]))
        }
        GGUF_TYPE_INT8 => {
            let mut buf = [0u8; 1];
            reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
            Ok(MetadataValue::Int8(buf[0] as i8))
        }
        GGUF_TYPE_UINT16 => {
            let mut buf = [0u8; 2];
            reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
            Ok(MetadataValue::Uint16(u16::from_le_bytes(buf)))
        }
        GGUF_TYPE_INT16 => {
            let mut buf = [0u8; 2];
            reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
            Ok(MetadataValue::Int16(i16::from_le_bytes(buf)))
        }
        GGUF_TYPE_UINT32 => Ok(MetadataValue::Uint32(read_u32(reader)?)),
        GGUF_TYPE_INT32 => Ok(MetadataValue::Int32(read_u32(reader)? as i32)),
        GGUF_TYPE_FLOAT32 => Ok(MetadataValue::Float32(read_f32(reader)?)),
        GGUF_TYPE_BOOL => {
            let mut buf = [0u8; 1];
            reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
            Ok(MetadataValue::Bool(buf[0] != 0))
        }
        GGUF_TYPE_STRING => Ok(MetadataValue::String(read_string(reader)?)),
        GGUF_TYPE_UINT64 => Ok(MetadataValue::Uint64(read_u64(reader)?)),
        GGUF_TYPE_INT64 => {
            let mut buf = [0u8; 8];
            reader.read_exact(&mut buf).map_err(|e| InfernixError::GgufParseError(e.to_string()))?;
            Ok(MetadataValue::Int64(i64::from_le_bytes(buf)))
        }
        GGUF_TYPE_FLOAT64 => Ok(MetadataValue::Float64(read_f64(reader)?)),
        GGUF_TYPE_ARRAY => {
            let elem_type = read_u32(reader)?;
            let len = read_u64(reader)? as usize;

            // Sanity check: metadata arrays should never be unreasonably large
            // Max reasonable size: 1M elements (e.g., vocab tokens)
            const MAX_METADATA_ARRAY_LEN: usize = 1_000_000;
            if len > MAX_METADATA_ARRAY_LEN {
                return Err(InfernixError::GgufParseError(
                    format!("Metadata array length {} exceeds maximum {}", len, MAX_METADATA_ARRAY_LEN)
                ));
            }

            let mut arr = Vec::new();
            arr.try_reserve(len)
                .map_err(|_| InfernixError::GgufParseError(
                    format!("Failed to allocate metadata array with {} elements", len)
                ))?;

            for _ in 0..len {
                arr.push(read_metadata_value(reader, elem_type)?);
            }
            Ok(MetadataValue::Array(arr))
        }
        _ => Err(InfernixError::GgufParseError(
            format!("Unknown metadata type: {vtype}")
        )),
    }
}

fn ggml_to_dtype(ggml_type: u32) -> Option<DType> {
    match ggml_type {
        GGML_TYPE_F32 => Some(DType::F32),
        GGML_TYPE_F16 => Some(DType::F16),
        GGML_TYPE_BF16 => Some(DType::Bf16),
        GGML_TYPE_Q4_0 => Some(DType::Q4_0),
        GGML_TYPE_Q4_1 => Some(DType::Q4_1),
        GGML_TYPE_Q5_0 => Some(DType::Q5_0),
        GGML_TYPE_Q5_1 => Some(DType::Q5_1),
        GGML_TYPE_Q8_0 => Some(DType::Q8_0),
        GGML_TYPE_Q8_1 => Some(DType::Q8_1),
        GGML_TYPE_Q2_K => Some(DType::Q2_K),
        GGML_TYPE_Q3_K => Some(DType::Q3_K),
        GGML_TYPE_Q4_K => Some(DType::Q4_K),
        GGML_TYPE_Q5_K => Some(DType::Q5_K),
        GGML_TYPE_Q6_K => Some(DType::Q6_K),
        GGML_TYPE_Q8_K => Some(DType::Q8_K),
        GGML_TYPE_IQ2_XXS => Some(DType::IQ2_XXS),
        GGML_TYPE_IQ2_XS => Some(DType::IQ2_XS),
        GGML_TYPE_IQ3_XXS => Some(DType::IQ3_XXS),
        GGML_TYPE_IQ1_S => Some(DType::IQ1_S),
        GGML_TYPE_IQ4_NL => Some(DType::IQ4_NL),
        GGML_TYPE_IQ3_S => Some(DType::IQ3_S),
        GGML_TYPE_IQ2_S => Some(DType::IQ2_S),
        GGML_TYPE_IQ4_XS => Some(DType::IQ4_XS),
        GGML_TYPE_IQ1_M => Some(DType::IQ1_M),
        GGML_TYPE_TQ1_0 => Some(DType::TQ1_0),
        GGML_TYPE_TQ2_0 => Some(DType::TQ2_0),
        GGML_TYPE_MXFP4 => Some(DType::MXFP4),
        GGML_TYPE_NVFP4 => Some(DType::NVFP4),
        GGML_TYPE_Q1_0 => Some(DType::Q1_0),
        GGML_TYPE_Q2_0 => Some(DType::Q2_0),
        _ => None,
    }
}

/// Calculate the total byte size of a tensor given its GGML dtype and element count.
/// For quantized types, this accounts for block structure.
fn tensor_byte_size(ggml_type: u32, n_elements: usize) -> Option<usize> {
    let (block_elements, block_bytes) = match ggml_type {
        // Unpacked types: 1 element = N bytes
        GGML_TYPE_F32 => return n_elements.checked_mul(4),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => return n_elements.checked_mul(2),

        // Quantized types: block_elements elements per block, block_bytes bytes per block
        GGML_TYPE_Q4_0 => (32, 18),
        GGML_TYPE_Q4_1 => (32, 20),
        GGML_TYPE_Q5_0 => (32, 22),
        GGML_TYPE_Q5_1 => (32, 24),
        GGML_TYPE_Q8_0 => (32, 34),
        GGML_TYPE_Q8_1 => (32, 40),
        GGML_TYPE_Q2_K => (256, 84),
        GGML_TYPE_Q3_K => (256, 110),
        GGML_TYPE_Q4_K => (256, 144),
        GGML_TYPE_Q5_K => (256, 176),
        GGML_TYPE_Q6_K => (256, 210),
        // NEW-027 fix: sizes below now match the real GGML structs
        // (ggml-common.h static_asserts, QK_K=256), transcribed 2026-09-15.
        // Q8_K: 4 (f32 d) + 256 (qs i8) + 16*2 (bsums i16) = 292
        GGML_TYPE_Q8_K => (256, 292),
        // IQ2_XXS: 2 (f16 d) + 256/8*2 (qs u16) = 2 + 64 = 66
        GGML_TYPE_IQ2_XXS => (256, 66),
        // IQ2_XS: 2 + 64 + 8 (scales) = 74
        GGML_TYPE_IQ2_XS => (256, 74),
        // IQ3_XXS: 2 + 3*256/8 (qs) = 2 + 96 = 98
        GGML_TYPE_IQ3_XXS => (256, 98),
        // IQ1_S: 2 + 256/8 (qs) + 256/32*2 (qh u16) = 2 + 32 + 16 = 50
        GGML_TYPE_IQ1_S => (256, 50),
        // IQ4_NL: QK4_NL=32: 2 (f16 d) + 32/2 (qs) = 18
        GGML_TYPE_IQ4_NL => (32, 18),
        // IQ3_S: 2 + 64 (qs) + 8 (qh) + 32 (signs) + 4 (scales IQ3S_N_SCALE=QK_K/64) = 110
        GGML_TYPE_IQ3_S => (256, 110),
        // IQ2_S: 2 + 64 (qs QK_K/4) + 8 (qh QK_K/32) + 8 (scales QK_K/32) = 82
        GGML_TYPE_IQ2_S => (256, 82),
        // IQ4_XS: 2 + 2 (scales_h u16) + 4 (scales_l QK_K/64) + 128 (qs QK_K/2) = 136
        GGML_TYPE_IQ4_XS => (256, 136),
        // Sizes for the remaining types come from the decoder's block table.
        t => match infernix_tensor::ggml_quant::QFmt::from_ggml_type(t) {
            Some(f) => (f.block_weights(), f.block_bytes()),
            None => return None,
        },
    };

    let n_blocks = (n_elements + block_elements - 1) / block_elements;
    n_blocks.checked_mul(block_bytes)
}
