# cudarc Patch for CUDA Graph Capture

## Problem
`CudaSlice::device_ptr()` calls `cuStreamWaitEvent()` which breaks `cuStreamBeginCapture()`.

## Patch (add to cudarc `src/driver/safe/core.rs`)

```rust
// Add to impl<T: DeviceRepr> CudaSlice<T> { ... }

/// Get raw device pointer WITHOUT stream synchronization.
/// Use ONLY during CUDA graph capture where event-based sync is not needed.
/// # Safety
/// Caller must ensure no concurrent access to this memory.
pub unsafe fn device_ptr_unchecked(&self) -> sys::CUdeviceptr {
    self.cu_device_ptr
}
```

## Location
File: `~/.cargo/registry/src/index.crates.io-*/cudarc-0.19.7/src/driver/safe/core.rs`
After line ~1177 (after the existing `device_ptr` impl).

## After Patch
In `infernix-tensor/src/cuda.rs`, update `raw_device_ptr`:
```rust
pub fn raw_device_ptr<T: ...>(&self, slice: &CudaSlice<T>) -> CUdeviceptr {
    unsafe { slice.device_ptr_unchecked() }
}
```

This eliminates `cuStreamWaitEvent` during graph capture.
