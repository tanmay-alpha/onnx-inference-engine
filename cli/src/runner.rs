//! FFI bindings to the Crucible C ABI (engine/include/crucible/c_api.h).
//!
//!   1. Public Rust API — `Model`, `ModelInfo`, `Tensor`, `CrucibleError`,
//!      `top_k_indices`. Safe Rust: no raw pointers escape this module
//!      (model metadata strings are copied out while the model is alive).
//!   2. `extern "C"` block — mirrors c_api.h; the library is linked at build
//!      time by build.rs (`CRUCIBLE_LIB_DIR`).
//!   3. Ownership — `crucible_run` mallocs each output's shape array and data
//!      buffer; `OutputBuffers` frees every non-null pointer with
//!      `crucible_free_array` on every path (success, engine error, or a
//!      malformed descriptor detected here).
//!
//! Engine errors carry the thread-local `crucible_last_error()` text, which
//! is formatted by the engine as `"<CRUCIBLE_ERR_*>: <message>"`.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::time::{Duration, Instant};

use thiserror::Error;

// ---------------------------------------------------------------------------
// FFI types — mirror engine/include/crucible/c_api.h verbatim.
// ---------------------------------------------------------------------------

/// `CrucibleStatus` as returned over the ABI. Kept as a raw `i32` so an
/// unexpected value from the library can never be UB.
type RawStatus = i32;
const STATUS_OK: RawStatus = 0;

/// `CRUCIBLE_ABI_VERSION` this client was written against.
const ABI_VERSION: u32 = 1;

/// Mirrors `CrucibleModelInfo`. The name arrays are owned by the model and
/// valid only until it is freed, so this never leaves the module.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct RawModelInfo {
    abi_version:      u32,
    num_inputs:       i32,
    num_outputs:      i32,
    num_initializers: i32,
    num_nodes:        i32,
    input_names:      *const *const c_char,
    output_names:     *const *const c_char,
}

/// Mirrors `CrucibleTensorDesc`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
struct TensorDesc {
    shape: *mut i64,
    rank:  i32,
    size:  i64,
    data:  *const f32,
}

#[repr(C)]
struct CrucibleModelOpaque {
    _private: [u8; 0],
}
type CrucibleModelHandle = *mut CrucibleModelOpaque;

extern "C" {
    fn crucible_load(path: *const c_char) -> CrucibleModelHandle;
    fn crucible_free(model: CrucibleModelHandle);
    fn crucible_model_info(model: CrucibleModelHandle, out: *mut RawModelInfo) -> RawStatus;
    fn crucible_run(
        model:        CrucibleModelHandle,
        input_descs:  *const TensorDesc,
        num_inputs:   i32,
        outputs:      *mut *mut f32,
        output_descs: *mut TensorDesc,
        num_outputs:  i32,
    ) -> RawStatus;
    fn crucible_last_error() -> *const c_char;
    fn crucible_free_array(ptr: *mut c_void);
}

// ---------------------------------------------------------------------------
// Public error type
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum CrucibleError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("I/O failure: {0}")]
    Io(String),
    #[error("parse failure: {0}")]
    Parse(String),
    #[error("runtime failure: {0}")]
    Runtime(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("internal error: {0}")]
    Internal(String),
}

/// Text of `crucible_last_error()` for this thread, if any.
fn last_error() -> Option<String> {
    // SAFETY: the engine returns NULL or a NUL-terminated string valid until
    // the next fallible call on this thread; we copy it immediately.
    unsafe {
        let p = crucible_last_error();
        (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned())
    }
}

impl CrucibleError {
    /// Build an error from a status code plus the engine's last error text.
    fn from_status(s: RawStatus) -> Self {
        let detail = last_error().unwrap_or_else(|| format!("engine returned status {s} without a message"));
        match s {
            1 => CrucibleError::InvalidArgument(detail),
            2 => CrucibleError::Io(detail),
            3 => CrucibleError::Parse(detail),
            4 => CrucibleError::Runtime(detail),
            5 => CrucibleError::Unsupported(detail),
            _ => CrucibleError::Internal(detail),
        }
    }

    /// `crucible_load` returns NULL rather than a status; recover the status
    /// from the `"<CRUCIBLE_ERR_*>: ..."` prefix of the stored message.
    fn from_load_failure() -> Self {
        let Some(detail) = last_error() else {
            return CrucibleError::Internal("crucible_load returned NULL without an error message".into());
        };
        let status = [
            ("CRUCIBLE_ERR_INVALID_ARGUMENT", 1),
            ("CRUCIBLE_ERR_IO", 2),
            ("CRUCIBLE_ERR_PARSE", 3),
            ("CRUCIBLE_ERR_RUNTIME", 4),
            ("CRUCIBLE_ERR_UNSUPPORTED", 5),
        ]
        .iter()
        .find(|(prefix, _)| detail.strip_prefix(prefix).is_some_and(|rest| rest.starts_with(':')))
        .map_or(6, |&(_, s)| s);
        match status {
            1 => CrucibleError::InvalidArgument(detail),
            2 => CrucibleError::Io(detail),
            3 => CrucibleError::Parse(detail),
            4 => CrucibleError::Runtime(detail),
            5 => CrucibleError::Unsupported(detail),
            _ => CrucibleError::Internal(detail),
        }
    }
}

// ---------------------------------------------------------------------------
// Output buffer ownership
// ---------------------------------------------------------------------------

/// Output slots handed to `crucible_run`. Every non-null shape/data pointer
/// is engine-malloc'd and released exactly once in `Drop`.
struct OutputBuffers {
    data:  Vec<*mut f32>,
    descs: Vec<TensorDesc>,
}

impl OutputBuffers {
    fn new(n: usize) -> Self {
        OutputBuffers {
            data:  vec![std::ptr::null_mut(); n],
            descs: vec![
                TensorDesc { shape: std::ptr::null_mut(), rank: 0, size: 0, data: std::ptr::null() };
                n
            ],
        }
    }

    /// Copy output `i` into an owned tensor, validating the descriptor.
    fn to_tensor(&self, i: usize) -> Result<Tensor, CrucibleError> {
        let d = self.descs[i];
        let buf = self.data[i];
        if d.rank < 0 || d.size < 0 {
            return Err(CrucibleError::Internal(format!(
                "engine returned output {i} with rank {} and size {}", d.rank, d.size)));
        }
        let (rank, size) = (d.rank as usize, d.size as usize);
        if rank > 0 && d.shape.is_null() {
            return Err(CrucibleError::Internal(format!(
                "engine returned output {i} with rank {rank} but a null shape")));
        }
        if size > 0 && buf.is_null() {
            return Err(CrucibleError::Internal(format!(
                "engine returned output {i} with {size} elements but a null data buffer")));
        }
        let shape = if rank == 0 {
            Vec::new()
        } else {
            // SAFETY: non-null, engine wrote `rank` dims.
            unsafe { std::slice::from_raw_parts(d.shape, rank) }.to_vec()
        };
        let expected = shape.iter().try_fold(1usize, |acc, &x| usize::try_from(x).ok().and_then(|x| acc.checked_mul(x)));
        if expected != Some(size) {
            return Err(CrucibleError::Internal(format!(
                "engine returned output {i} with shape {shape:?} but {size} elements")));
        }
        let data = if size == 0 {
            Vec::new()
        } else {
            // SAFETY: non-null, engine wrote `size` floats.
            unsafe { std::slice::from_raw_parts(buf, size) }.to_vec()
        };
        Ok(Tensor { shape, data })
    }
}

impl Drop for OutputBuffers {
    fn drop(&mut self) {
        for (buf, desc) in self.data.iter().zip(&self.descs) {
            // SAFETY: each pointer is either NULL or was malloc'd by the
            // engine for this call and not yet freed. On failure the engine
            // leaves slots NULL or frees+NULLs them itself.
            unsafe {
                if !buf.is_null() {
                    crucible_free_array(*buf as *mut c_void);
                }
                if !desc.shape.is_null() {
                    crucible_free_array(desc.shape as *mut c_void);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public model handle
// ---------------------------------------------------------------------------

/// Static model metadata, copied out of the engine (`crucible_model_info`).
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub abi_version:      u32,
    pub num_initializers: i32,
    pub num_nodes:        i32,
    /// Runtime inputs (initializers excluded), in graph order.
    pub input_names:      Vec<String>,
    pub output_names:     Vec<String>,
}

/// Owning handle to a loaded Crucible model. Drop releases it via `crucible_free`.
pub struct Model {
    handle:      CrucibleModelHandle,
    num_inputs:  usize,
    num_outputs: usize,
}

impl Model {
    /// Load and parse a .onnx file through `crucible_load`.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, CrucibleError> {
        let path_str = path.as_ref().to_str().ok_or_else(|| {
            CrucibleError::InvalidArgument("path is not UTF-8".into())
        })?;
        let cpath = CString::new(path_str)
            .map_err(|_| CrucibleError::InvalidArgument("path contains NUL".into()))?;
        // SAFETY: cpath is a valid C string for the duration of the call.
        let handle = unsafe { crucible_load(cpath.as_ptr()) };
        if handle.is_null() {
            return Err(CrucibleError::from_load_failure());
        }
        // Owned from here on, so an early return below frees the handle.
        let mut model = Model { handle, num_inputs: 0, num_outputs: 0 };
        let raw = model.raw_info()?;
        let count = |n: i32, what: &str| {
            usize::try_from(n).map_err(|_| CrucibleError::Internal(format!("engine reported {n} {what}")))
        };
        model.num_inputs = count(raw.num_inputs, "inputs")?;
        model.num_outputs = count(raw.num_outputs, "outputs")?;
        Ok(model)
    }

    /// `crucible_model_info`, rejecting a library built for another ABI.
    fn raw_info(&self) -> Result<RawModelInfo, CrucibleError> {
        let mut info = std::mem::MaybeUninit::<RawModelInfo>::uninit();
        // SAFETY: `info` is a valid out-pointer; read only on success.
        let s = unsafe { crucible_model_info(self.handle, info.as_mut_ptr()) };
        if s != STATUS_OK {
            return Err(CrucibleError::from_status(s));
        }
        // SAFETY: status OK means every field was written.
        let info = unsafe { info.assume_init() };
        if info.abi_version != ABI_VERSION {
            return Err(CrucibleError::Internal(format!(
                "libcrucible reports ABI version {}, but this CLI was built for version {ABI_VERSION}",
                info.abi_version
            )));
        }
        Ok(info)
    }

    /// Static metadata snapshot with the IO names copied out.
    pub fn info(&self) -> Result<ModelInfo, CrucibleError> {
        let raw = self.raw_info()?;
        // SAFETY: the arrays and strings are owned by the model, which `self`
        // keeps alive for this call; they are copied before returning.
        let (input_names, output_names) = unsafe {
            (
                c_str_array(raw.input_names, raw.num_inputs, "input")?,
                c_str_array(raw.output_names, raw.num_outputs, "output")?,
            )
        };
        Ok(ModelInfo {
            abi_version: raw.abi_version,
            num_initializers: raw.num_initializers,
            num_nodes: raw.num_nodes,
            input_names,
            output_names,
        })
    }

    /// Run one inference and return the model's first output — the only one
    /// the engine computes (`crucible_run` reports further outputs as absent).
    pub fn run(&self, inputs: &[Tensor]) -> Result<Tensor, CrucibleError> {
        self.run_timed(inputs).map(|(out, _)| out)
    }

    /// Like `run`, also returning the wall-clock time of the `crucible_run`
    /// FFI call alone (excludes descriptor setup and copying outputs out).
    pub fn run_timed(&self, inputs: &[Tensor]) -> Result<(Tensor, Duration), CrucibleError> {
        if inputs.len() != self.num_inputs {
            return Err(CrucibleError::InvalidArgument(format!(
                "model has {} runtime input(s) but {} tensor(s) were supplied",
                self.num_inputs,
                inputs.len()
            )));
        }
        if self.num_outputs == 0 {
            return Err(CrucibleError::InvalidArgument("model declares no outputs".into()));
        }
        let in_descs: Vec<TensorDesc> = inputs
            .iter()
            .map(|t| TensorDesc {
                // The engine only reads through this pointer.
                shape: t.shape.as_ptr() as *mut i64,
                rank:  t.shape.len() as i32,
                size:  t.data.len() as i64,
                data:  t.data.as_ptr(),
            })
            .collect();
        let mut outs = OutputBuffers::new(self.num_outputs);

        let t0 = Instant::now();
        // SAFETY: input descriptors borrow `inputs`, which outlives the call;
        // output arrays have exactly `num_outputs` slots as the ABI requires.
        let s = unsafe {
            crucible_run(
                self.handle,
                in_descs.as_ptr(),
                in_descs.len() as i32,
                outs.data.as_mut_ptr(),
                outs.descs.as_mut_ptr(),
                self.num_outputs as i32,
            )
        };
        let elapsed = t0.elapsed();
        if s != STATUS_OK {
            return Err(CrucibleError::from_status(s));
        }
        Ok((outs.to_tensor(0)?, elapsed))
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: handle came from a successful crucible_load and is freed once.
        unsafe { crucible_free(self.handle) }
    }
}

/// Copy `num` engine-owned C strings out of `ptr`.
///
/// SAFETY: when `num > 0` and `ptr` is non-null, `ptr` must point at `num`
/// pointers, each NULL or a valid NUL-terminated string.
unsafe fn c_str_array(ptr: *const *const c_char, num: i32, what: &str) -> Result<Vec<String>, CrucibleError> {
    let n = usize::try_from(num)
        .map_err(|_| CrucibleError::Internal(format!("engine reported {num} {what} names")))?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(CrucibleError::Internal(format!("engine reported {n} {what} names but a null array")));
    }
    std::slice::from_raw_parts(ptr, n)
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            if p.is_null() {
                Err(CrucibleError::Internal(format!("engine returned a null {what} name at index {i}")))
            } else {
                Ok(CStr::from_ptr(p).to_string_lossy().into_owned())
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Public Tensor
// ---------------------------------------------------------------------------

/// Owned float32 tensor with row-major storage.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<i64>,
    pub data:  Vec<f32>,
}

impl Tensor {
    /// Read a JSON tensor file: `{ "shape": [N, C, H, W], "data": [..] }`.
    pub fn from_json_file(path: &Path) -> Result<Self, CrucibleError> {
        let s = std::fs::read_to_string(path)
            .map_err(|e| CrucibleError::Io(format!("cannot read input '{}': {e}", path.display())))?;
        Self::from_json_str(&s)
    }

    /// Parse `{ "shape": [..], "data": [..] }`; the shape product must equal
    /// the data length and every value must be representable as a float32.
    pub fn from_json_str(s: &str) -> Result<Self, CrucibleError> {
        let v: serde_json::Value =
            serde_json::from_str(s).map_err(|e| CrucibleError::InvalidArgument(
                format!("input is not valid JSON: {e}")))?;
        let shape_v = v.get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| CrucibleError::InvalidArgument(
                "input JSON missing 'shape' array".into()))?;
        let mut shape = Vec::with_capacity(shape_v.len());
        for d in shape_v {
            let val = d.as_i64().ok_or_else(|| CrucibleError::InvalidArgument(
                format!("input JSON shape entries must be integers, got {d}")))?;
            if val < 0 {
                return Err(CrucibleError::InvalidArgument(
                    format!("negative dimension in shape: {val}")));
            }
            shape.push(val);
        }
        let data_v = v.get("data")
            .and_then(|x| x.as_array())
            .ok_or_else(|| CrucibleError::InvalidArgument(
                "input JSON missing 'data' array".into()))?;
        let mut data = Vec::with_capacity(data_v.len());
        for (i, x) in data_v.iter().enumerate() {
            let f = x.as_f64()
                .map(|f| f as f32)
                .ok_or_else(|| CrucibleError::InvalidArgument(
                    format!("input JSON data[{i}] must be a number, got {x}")))?;
            if !f.is_finite() {
                return Err(CrucibleError::InvalidArgument(
                    format!("input JSON data[{i}] = {x} is outside the float32 range")));
            }
            data.push(f);
        }
        let expected = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| CrucibleError::InvalidArgument(
                format!("shape dimensions overflow: {shape:?}")))?;
        if expected != data.len() {
            return Err(CrucibleError::InvalidArgument(format!(
                "input shape product {expected} != data length {}",
                data.len())));
        }
        Ok(Tensor { shape, data })
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Top-k (index, value) pairs by descending value; NaNs are skipped.
pub fn top_k_indices(values: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut indexed: Vec<(usize, f32)> = values.iter()
        .copied()
        .enumerate()
        .filter(|(_, val)| !val.is_nan())
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed.truncate(k);
    indexed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn invalid(s: &str) -> String {
        match Tensor::from_json_str(s) {
            Err(CrucibleError::InvalidArgument(m)) => m,
            other => panic!("{s}: expected InvalidArgument, got {other:?}"),
        }
    }

    #[test]
    fn test_tensor_from_json() {
        let t = Tensor::from_json_str(r#"{"shape":[2,2],"data":[1,2.5,-3,4e3]}"#).unwrap();
        assert_eq!((t.shape, t.data), (vec![2, 2], vec![1.0, 2.5, -3.0, 4000.0]));
        // Rank-0 scalar holds exactly one value.
        let t = Tensor::from_json_str(r#"{"shape":[],"data":[7]}"#).unwrap();
        assert_eq!((t.shape.len(), t.data), (0, vec![7.0]));

        assert!(invalid("[1,2]").contains("missing 'shape'"));
        assert!(invalid(r#"{"shape":[2]}"#).contains("missing 'data'"));
        assert!(invalid(r#"{"shape":[1.5],"data":[1]}"#).contains("integers"));
        assert!(invalid(r#"{"shape":[-1],"data":[]}"#).contains("negative"));
        assert!(invalid(r#"{"shape":[3],"data":[1,2]}"#).contains("!= data length"));
        assert!(invalid(r#"{"shape":[1],"data":["x"]}"#).contains("data[0] must be a number"));
        assert!(invalid(r#"{"shape":[2],"data":[1,1e39]}"#).contains("outside the float32 range"));
        assert!(invalid(r#"{"shape":[4294967296,4294967296,4294967296],"data":[]}"#).contains("overflow"));
        assert!(invalid("{").contains("not valid JSON"));
    }

    #[test]
    fn test_top_k_indices() {
        let top = top_k_indices(&[0.1, f32::NAN, 0.7, 0.2], 2);
        assert_eq!(top, vec![(2, 0.7), (3, 0.2)]);
        assert_eq!(top_k_indices(&[1.0], 5), vec![(0, 1.0)]);
    }
}
