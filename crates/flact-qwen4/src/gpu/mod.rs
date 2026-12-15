//! RTX 4060 (SM 8.9) CUDA Graph & ultra-fast `Qwen4-35B-A3B` (`qwen4exp`) kernel runtime.
//!
//! When compiled on a host with `/opt/cuda/bin/nvcc`, `build.rs` emits `cfg(flact_cuda)` and
//! links `libflact_qwen4_gpu.a`, exposing both the raw [`ffi`] bindings and safe RAII
//! wrappers ([`CudaStream`], [`CudaBuf`], [`CudaGraph`]).

#[cfg(flact_cuda)]
pub mod ffi;

// Always-available architecture & `.fqe` layout constants (so host code can share them
// even when compiled on non-CUDA platforms).
pub const QWEN4_HIDDEN: usize = 2048;
pub const QWEN4_MOE_INTER: usize = 512;
pub const QWEN4_SH_INTER: usize = 512;
pub const QWEN4_NUM_EXPERTS: usize = 256;
pub const QWEN4_TOP_K: usize = 8;
pub const QWEN4_HC_MULT: usize = 4;
pub const QWEN4_HC_DIM: usize = 8192;
pub const QWEN4_HC_LR: usize = 256;
pub const QWEN4_HC_DOWN_INJECT: usize = 260;
pub const QWEN4_HC_SCRATCH_BYTES_PER_TOK: usize = 45_056;

pub const FQE_HDR_BYTES: usize = 8_192;
pub const FQE_B2_NEURONS_OFF: usize = 270_336;
pub const FQE_B2_STRIDE: usize = 794_624;
pub const FQE_L1_NEURONS_OFF: usize = 139_264;
pub const FQE_L1_STRIDE: usize = 401_408;
pub const FQE_Q4_NEURONS_OFF: usize = 532_480;
pub const FQE_Q4_STRIDE: usize = 1_581_056;

/// Returns `true` if `flact-qwen4` was compiled with SM 8.9 CUDA kernel support.
#[inline]
pub const fn cuda_available() -> bool {
    cfg!(flact_cuda)
}

#[cfg(flact_cuda)]
mod runtime_raii {
    use super::ffi;
    use std::ffi::c_void;
    use std::marker::PhantomData;
    use std::mem;
    use std::ptr;

    #[inline]
    pub fn check_cuda(code: i32, op: &'static str) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("CUDA error {code} in {op}"))
        }
    }

    /// Queries `(free_bytes, total_bytes)` on the active CUDA device.
    pub fn vram_mem_info() -> Result<(usize, usize), String> {
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        check_cuda(
            unsafe { ffi::qwen4_gpu_mem_info(&mut free_b, &mut total_b) },
            "qwen4_gpu_mem_info",
        )?;
        Ok((free_b, total_b))
    }

    /// RAII non-blocking `cudaStream_t` (`cudaStreamNonBlocking`, ready for CUDA Graph capture).
    pub struct CudaStream {
        raw: *mut c_void,
    }

    unsafe impl Send for CudaStream {}

    impl CudaStream {
        pub fn new() -> Result<Self, String> {
            let mut raw = ptr::null_mut();
            check_cuda(
                unsafe { ffi::qwen4_gpu_stream_create(&mut raw) },
                "qwen4_gpu_stream_create",
            )?;
            Ok(Self { raw })
        }

        #[inline]
        pub fn as_ptr(&self) -> *mut c_void {
            self.raw
        }

        pub fn synchronize(&self) -> Result<(), String> {
            check_cuda(
                unsafe { ffi::qwen4_gpu_stream_sync(self.raw) },
                "qwen4_gpu_stream_sync",
            )
        }

        pub fn wait_event(&self, event: &CudaEvent) -> Result<(), String> {
            check_cuda(
                unsafe { ffi::qwen4_gpu_stream_wait_event(self.raw, event.as_ptr()) },
                "qwen4_gpu_stream_wait_event",
            )
        }
    }

    /// RAII non-timing `cudaEvent_t` (`cudaEventDisableTiming`) for zero-overhead cross-stream sync.
    pub struct CudaEvent {
        raw: *mut c_void,
    }

    unsafe impl Send for CudaEvent {}

    impl CudaEvent {
        pub fn new() -> Result<Self, String> {
            let mut raw = ptr::null_mut();
            check_cuda(
                unsafe { ffi::qwen4_gpu_event_create(&mut raw) },
                "qwen4_gpu_event_create",
            )?;
            Ok(Self { raw })
        }

        #[inline]
        pub fn as_ptr(&self) -> *mut c_void {
            self.raw
        }

        pub fn record(&self, stream: &CudaStream) -> Result<(), String> {
            check_cuda(
                unsafe { ffi::qwen4_gpu_event_record(self.raw, stream.as_ptr()) },
                "qwen4_gpu_event_record",
            )
        }

        pub fn synchronize(&self) -> Result<(), String> {
            check_cuda(
                unsafe { ffi::qwen4_gpu_event_sync(self.raw) },
                "qwen4_gpu_event_sync",
            )
        }
    }

    impl Drop for CudaEvent {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = ffi::qwen4_gpu_event_destroy(self.raw);
                }
                self.raw = ptr::null_mut();
            }
        }
    }

    /// Page-locked (`cudaHostAlloc`) host buffer for true async zero-staging PCIe DMA.
    pub struct PinnedBuf<T: Copy> {
        ptr: *mut T,
        len: usize,
        _marker: PhantomData<T>,
    }

    unsafe impl<T: Copy + Send> Send for PinnedBuf<T> {}

    impl<T: Copy> PinnedBuf<T> {
        pub fn alloc_zeroed(len: usize) -> Result<Self, String> {
            if len == 0 {
                return Ok(Self {
                    ptr: ptr::null_mut(),
                    len: 0,
                    _marker: PhantomData,
                });
            }
            let bytes = len
                .checked_mul(mem::size_of::<T>())
                .ok_or_else(|| "PinnedBuf byte size overflow".to_string())?;
            let mut raw = ptr::null_mut();
            check_cuda(
                unsafe { ffi::qwen4_gpu_host_alloc_pinned(&mut raw, bytes) },
                "qwen4_gpu_host_alloc_pinned",
            )?;
            unsafe {
                ptr::write_bytes(raw as *mut u8, 0, bytes);
            }
            Ok(Self {
                ptr: raw as *mut T,
                len,
                _marker: PhantomData,
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[T] {
            if self.len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }

        #[inline]
        pub fn as_mut_slice(&mut self) -> &mut [T] {
            if self.len == 0 {
                &mut []
            } else {
                unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
            }
        }
    }

    impl<T: Copy> std::ops::Deref for PinnedBuf<T> {
        type Target = [T];
        #[inline]
        fn deref(&self) -> &[T] {
            self.as_slice()
        }
    }

    impl<T: Copy> std::ops::DerefMut for PinnedBuf<T> {
        #[inline]
        fn deref_mut(&mut self) -> &mut [T] {
            self.as_mut_slice()
        }
    }

    impl<T: Copy> Drop for PinnedBuf<T> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = ffi::qwen4_gpu_host_free_pinned(self.ptr as *mut c_void);
                }
                self.ptr = ptr::null_mut();
            }
        }
    }

    impl Drop for CudaStream {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = ffi::qwen4_gpu_stream_destroy(self.raw);
                }
                self.raw = ptr::null_mut();
            }
        }
    }

    /// Typed RAII device buffer allocated with `cudaMalloc`.
    pub struct CudaBuf<T: Copy> {
        ptr: *mut T,
        len: usize,
        _marker: PhantomData<T>,
    }

    unsafe impl<T: Copy + Send> Send for CudaBuf<T> {}

    impl<T: Copy> CudaBuf<T> {
        pub fn alloc(len: usize) -> Result<Self, String> {
            if len == 0 {
                return Ok(Self {
                    ptr: ptr::null_mut(),
                    len: 0,
                    _marker: PhantomData,
                });
            }
            let bytes = len
                .checked_mul(mem::size_of::<T>())
                .ok_or_else(|| "CudaBuf byte size overflow".to_string())?;
            let mut raw = ptr::null_mut();
            check_cuda(
                unsafe { ffi::qwen4_gpu_malloc(&mut raw, bytes) },
                "qwen4_gpu_malloc",
            )?;
            Ok(Self {
                ptr: raw as *mut T,
                len,
                _marker: PhantomData,
            })
        }

        pub fn alloc_zeroed(len: usize, stream: &CudaStream) -> Result<Self, String> {
            let mut buf = Self::alloc(len)?;
            buf.zero_async(stream)?;
            Ok(buf)
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        #[inline]
        pub fn byte_len(&self) -> usize {
            self.len * mem::size_of::<T>()
        }

        #[inline]
        pub fn as_ptr(&self) -> *const T {
            self.ptr
        }

        #[inline]
        pub fn as_mut_ptr(&mut self) -> *mut T {
            self.ptr
        }

        pub fn zero_async(&mut self, stream: &CudaStream) -> Result<(), String> {
            if self.len == 0 {
                return Ok(());
            }
            check_cuda(
                unsafe {
                    ffi::qwen4_gpu_memset_async(
                        self.ptr as *mut c_void,
                        0,
                        self.byte_len(),
                        stream.as_ptr(),
                    )
                },
                "qwen4_gpu_memset_async",
            )
        }

        pub fn copy_from_host_at_offset_async(
            &mut self,
            elem_offset: usize,
            src: &[T],
            stream: &CudaStream,
        ) -> Result<(), String> {
            if elem_offset.saturating_add(src.len()) > self.len {
                return Err(format!(
                    "H2D offset {elem_offset} + len {} exceeds CudaBuf len {}",
                    src.len(),
                    self.len
                ));
            }
            if src.is_empty() {
                return Ok(());
            }
            let bytes = src.len() * mem::size_of::<T>();
            check_cuda(
                unsafe {
                    ffi::qwen4_gpu_memcpy_h2d_async(
                        self.ptr.add(elem_offset) as *mut c_void,
                        src.as_ptr() as *const c_void,
                        bytes,
                        stream.as_ptr(),
                    )
                },
                "qwen4_gpu_memcpy_h2d_async",
            )
        }

        pub fn copy_from_host_async(
            &mut self,
            src: &[T],
            stream: &CudaStream,
        ) -> Result<(), String> {
            if src.len() > self.len {
                return Err(format!(
                    "H2D slice len {} exceeds CudaBuf len {}",
                    src.len(),
                    self.len
                ));
            }
            if src.is_empty() {
                return Ok(());
            }
            let bytes = src.len() * mem::size_of::<T>();
            check_cuda(
                unsafe {
                    ffi::qwen4_gpu_memcpy_h2d_async(
                        self.ptr as *mut c_void,
                        src.as_ptr() as *const c_void,
                        bytes,
                        stream.as_ptr(),
                    )
                },
                "qwen4_gpu_memcpy_h2d_async",
            )
        }

        pub fn copy_to_host_async(&self, dst: &mut [T], stream: &CudaStream) -> Result<(), String> {
            if dst.len() > self.len {
                return Err(format!(
                    "D2H slice len {} exceeds CudaBuf len {}",
                    dst.len(),
                    self.len
                ));
            }
            if dst.is_empty() {
                return Ok(());
            }
            let bytes = dst.len() * mem::size_of::<T>();
            check_cuda(
                unsafe {
                    ffi::qwen4_gpu_memcpy_d2h_async(
                        dst.as_mut_ptr() as *mut c_void,
                        self.ptr as *const c_void,
                        bytes,
                        stream.as_ptr(),
                    )
                },
                "qwen4_gpu_memcpy_d2h_async",
            )
        }

        pub fn copy_from_device_async(
            &mut self,
            src: &CudaBuf<T>,
            count: usize,
            stream: &CudaStream,
        ) -> Result<(), String> {
            if count > self.len || count > src.len {
                return Err(format!(
                    "D2D count {count} out of bounds (dst={}, src={})",
                    self.len, src.len
                ));
            }
            if count == 0 {
                return Ok(());
            }
            let bytes = count * mem::size_of::<T>();
            check_cuda(
                unsafe {
                    ffi::qwen4_gpu_memcpy_d2d_async(
                        self.ptr as *mut c_void,
                        src.ptr as *const c_void,
                        bytes,
                        stream.as_ptr(),
                    )
                },
                "qwen4_gpu_memcpy_d2d_async",
            )
        }
    }

    impl<T: Copy> Drop for CudaBuf<T> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = ffi::qwen4_gpu_free(self.ptr as *mut c_void);
                }
                self.ptr = ptr::null_mut();
            }
        }
    }

    /// RAII instantiated `cudaGraphExec_t` capturing an entire 40-layer forward pass
    /// (~480 kernels replayed in ONE CPU call with `< 0.3 ms` launch overhead!).
    pub struct CudaGraph {
        exec: *mut c_void,
    }

    unsafe impl Send for CudaGraph {}

    impl CudaGraph {
        /// Captures all CUDA work enqueued on `stream` inside `f`, instantiates the
        /// executable graph, and pre-uploads it to the GPU.
        pub fn capture<F>(stream: &CudaStream, f: F) -> Result<Self, String>
        where
            F: FnOnce(&CudaStream) -> Result<(), String>,
        {
            check_cuda(
                unsafe { ffi::qwen4_gpu_graph_begin_capture(stream.as_ptr()) },
                "qwen4_gpu_graph_begin_capture",
            )?;

            let body_res = f(stream);
            let mut exec = ptr::null_mut();
            let end_code = unsafe {
                ffi::qwen4_gpu_graph_end_and_instantiate(stream.as_ptr(), &mut exec)
            };

            if let Err(err) = body_res {
                if !exec.is_null() {
                    unsafe {
                        let _ = ffi::qwen4_gpu_graph_destroy(exec);
                    }
                }
                return Err(err);
            }
            check_cuda(end_code, "qwen4_gpu_graph_end_and_instantiate")?;

            let graph = Self { exec };
            check_cuda(
                unsafe { ffi::qwen4_gpu_graph_upload(graph.exec, stream.as_ptr()) },
                "qwen4_gpu_graph_upload",
            )?;
            Ok(graph)
        }

        #[inline]
        pub fn as_ptr(&self) -> *mut c_void {
            self.exec
        }

        /// Replays the entire captured graph on `stream` in one single host call.
        pub fn launch(&self, stream: &CudaStream) -> Result<(), String> {
            check_cuda(
                unsafe { ffi::qwen4_gpu_graph_launch(self.exec, stream.as_ptr()) },
                "qwen4_gpu_graph_launch",
            )
        }
    }

    impl Drop for CudaGraph {
        fn drop(&mut self) {
            if !self.exec.is_null() {
                unsafe {
                    let _ = ffi::qwen4_gpu_graph_destroy(self.exec);
                }
                self.exec = ptr::null_mut();
            }
        }
    }

    /// RAII cuBLAS handle used by `qwen4_prefill.cu` Tensor Core GEMMs.
    pub struct CublasHandle {
        raw: *mut c_void,
    }

    unsafe impl Send for CublasHandle {}

    impl CublasHandle {
        pub fn new() -> Result<Self, String> {
            let mut raw = ptr::null_mut();
            check_cuda(
                unsafe { ffi::qwen4_pf_cublas_create(&mut raw) },
                "qwen4_pf_cublas_create",
            )?;
            Ok(Self { raw })
        }

        #[inline]
        pub fn as_ptr(&self) -> *mut c_void {
            self.raw
        }
    }

    impl Drop for CublasHandle {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = ffi::qwen4_pf_cublas_destroy(self.raw);
                }
                self.raw = ptr::null_mut();
            }
        }
    }
}

#[cfg(flact_cuda)]
pub use runtime_raii::{
    check_cuda, vram_mem_info, CublasHandle, CudaBuf, CudaEvent, CudaGraph, CudaStream, PinnedBuf,
};
