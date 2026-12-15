use std::ffi::c_void;
use std::ptr;

const CUDA_MEMCPY_H2D: i32 = 1;
const CUDA_MEMCPY_D2H: i32 = 2;

const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;

const CUSOLVER_EIG_MODE_VECTOR: i32 = 1;
const CUBLAS_FILL_MODE_UPPER: i32 = 1;

#[link(name = "cudart")]
extern "C" {
    fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    fn cudaFree(dev_ptr: *mut c_void) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
    fn cudaMemset(dev_ptr: *mut c_void, value: i32, count: usize) -> i32;
    fn cudaDeviceSynchronize() -> i32;
}

#[link(name = "cublas")]
extern "C" {
    fn cublasCreate_v2(handle: *mut *mut c_void) -> i32;
    fn cublasDestroy_v2(handle: *mut c_void) -> i32;
    fn cublasSgemm_v2(
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: *const f32,
        c: *mut f32,
        ldc: i32,
    ) -> i32;
}

#[link(name = "cusolver")]
extern "C" {
    fn cusolverDnCreate(handle: *mut *mut c_void) -> i32;
    fn cusolverDnDestroy(handle: *mut c_void) -> i32;
    fn cusolverDnSsyevd_bufferSize(
        handle: *mut c_void,
        jobz: i32,
        uplo: i32,
        n: i32,
        a: *const f32,
        lda: i32,
        w: *const f32,
        lwork: *mut i32,
    ) -> i32;
    fn cusolverDnSsyevd(
        handle: *mut c_void,
        jobz: i32,
        uplo: i32,
        n: i32,
        a: *mut f32,
        lda: i32,
        w: *mut f32,
        work: *mut f32,
        lwork: i32,
        dev_info: *mut i32,
    ) -> i32;
}

fn check_cuda(code: i32, ctx: &str) {
    assert_eq!(code, 0, "CUDA error in {ctx}: code={code}");
}

pub struct GpuBuf<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> GpuBuf<T> {
    pub fn alloc(len: usize) -> Self {
        let mut raw: *mut c_void = ptr::null_mut();
        let bytes = len * std::mem::size_of::<T>();
        check_cuda(unsafe { cudaMalloc(&mut raw, bytes.max(4)) }, "cudaMalloc");
        Self {
            ptr: raw as *mut T,
            len,
        }
    }

    pub fn from_slice(data: &[T]) -> Self {
        let buf = Self::alloc(data.len());
        buf.copy_from_host(data);
        buf
    }

    pub fn zero(&self) {
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            check_cuda(unsafe { cudaMemset(self.ptr as *mut c_void, 0, bytes) }, "cudaMemset");
        }
    }

    pub fn copy_from_host(&self, data: &[T]) {
        assert_eq!(data.len(), self.len, "H2D len mismatch");
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            check_cuda(
                unsafe {
                    cudaMemcpy(
                        self.ptr as *mut c_void,
                        data.as_ptr() as *const c_void,
                        bytes,
                        CUDA_MEMCPY_H2D,
                    )
                },
                "cudaMemcpy H2D",
            );
        }
    }

    pub fn copy_to_host(&self, dst: &mut [T]) {
        assert_eq!(dst.len(), self.len, "D2H len mismatch");
        let bytes = self.len * std::mem::size_of::<T>();
        if bytes > 0 {
            check_cuda(
                unsafe {
                    cudaMemcpy(
                        dst.as_mut_ptr() as *mut c_void,
                        self.ptr as *const c_void,
                        bytes,
                        CUDA_MEMCPY_D2H,
                    )
                },
                "cudaMemcpy D2H",
            );
        }
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr
    }
}

impl<T> Drop for GpuBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFree(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct GpuCtx {
    cublas: *mut c_void,
    cusolver: *mut c_void,
}

impl GpuCtx {
    pub fn new() -> Self {
        let mut cublas = ptr::null_mut();
        let mut cusolver = ptr::null_mut();
        check_cuda(unsafe { cublasCreate_v2(&mut cublas) }, "cublasCreate_v2");
        check_cuda(unsafe { cusolverDnCreate(&mut cusolver) }, "cusolverDnCreate");
        let ctx = Self { cublas, cusolver };
        ctx.self_test();
        ctx
    }

    pub fn sync(&self) {
        check_cuda(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize");
    }

    /// Row-major SGEMM: C[m x n] = alpha * op(A) * op(B) + beta * C
    /// If trans_a=false: A is [m x k]; if trans_a=true: A is [k x m].
    /// If trans_b=false: B is [k x n]; if trans_b=true: B is [n x k].
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_rm(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &GpuBuf<f32>,
        b: &GpuBuf<f32>,
        beta: f32,
        c: &GpuBuf<f32>,
    ) {
        let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let lda = if trans_a { m } else { k } as i32;
        let ldb = if trans_b { k } else { n } as i32;
        let ldc = n as i32;
        check_cuda(
            unsafe {
                cublasSgemm_v2(
                    self.cublas,
                    op_b,
                    op_a,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha,
                    b.as_ptr(),
                    ldb,
                    a.as_ptr(),
                    lda,
                    &beta,
                    c.as_mut_ptr(),
                    ldc,
                )
            },
            "cublasSgemm_v2",
        );
    }

    /// Symmetric eigendecomposition of n x n matrix S (row-major == col-major).
    /// Returns (evals_desc[n], evecs_rows_desc[n x n]) where row k is eigenvector k (unit norm).
    pub fn syevd_desc(&self, sym_host: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
        assert_eq!(sym_host.len(), n * n);
        let d_a = GpuBuf::from_slice(sym_host);
        let d_w = GpuBuf::<f32>::alloc(n);
        let d_info = GpuBuf::<i32>::alloc(1);

        let mut lwork: i32 = 0;
        check_cuda(
            unsafe {
                cusolverDnSsyevd_bufferSize(
                    self.cusolver,
                    CUSOLVER_EIG_MODE_VECTOR,
                    CUBLAS_FILL_MODE_UPPER,
                    n as i32,
                    d_a.as_ptr(),
                    n as i32,
                    d_w.as_ptr(),
                    &mut lwork,
                )
            },
            "cusolverDnSsyevd_bufferSize",
        );
        let d_work = GpuBuf::<f32>::alloc(lwork.max(1) as usize);
        check_cuda(
            unsafe {
                cusolverDnSsyevd(
                    self.cusolver,
                    CUSOLVER_EIG_MODE_VECTOR,
                    CUBLAS_FILL_MODE_UPPER,
                    n as i32,
                    d_a.as_mut_ptr(),
                    n as i32,
                    d_w.as_mut_ptr(),
                    d_work.as_mut_ptr(),
                    lwork,
                    d_info.as_mut_ptr(),
                )
            },
            "cusolverDnSsyevd",
        );
        self.sync();

        let mut info = [0i32];
        d_info.copy_to_host(&mut info);
        assert_eq!(info[0], 0, "cusolverDnSsyevd failed with devInfo={}", info[0]);

        let mut w_asc = vec![0.0f32; n];
        let mut a_col = vec![0.0f32; n * n];
        d_w.copy_to_host(&mut w_asc);
        d_a.copy_to_host(&mut a_col);

        let mut evals_desc = vec![0.0f32; n];
        let mut evecs_rows = vec![0.0f32; n * n];
        for k in 0..n {
            let src = n - 1 - k;
            evals_desc[k] = w_asc[src];
            // Column `src` of col-major a_col is contiguous at [src*n .. (src+1)*n]
            evecs_rows[k * n..(k + 1) * n].copy_from_slice(&a_col[src * n..(src + 1) * n]);
        }
        (evals_desc, evecs_rows)
    }

    /// Exact rank-r truncated SVD via Gram eigendecomposition on GPU.
    /// Given W[m x n] row-major, returns (U_r[m x r] row-major, S_r[r], Vt_r[r x n] row-major)
    /// such that W ≈ U_r * diag(S_r) * Vt_r.
    pub fn truncated_svd(&self, w_host: &[f32], m: usize, n: usize, max_rank: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        assert_eq!(w_host.len(), m * n);
        let r = max_rank.min(m).min(n);
        let d_w = GpuBuf::from_slice(w_host);

        if m <= n {
            // S = W @ W^T [m x m]
            let d_gram = GpuBuf::<f32>::alloc(m * m);
            self.sgemm_rm(false, true, m, m, n, 1.0, &d_w, &d_w, 0.0, &d_gram);
            let mut gram_h = vec![0.0f32; m * m];
            d_gram.copy_to_host(&mut gram_h);
            let (evals, ut_full) = self.syevd_desc(&gram_h, m);

            let mut s_r = vec![0.0f32; r];
            let mut ut_r = vec![0.0f32; r * m];
            for k in 0..r {
                s_r[k] = evals[k].max(0.0).sqrt();
                ut_r[k * m..(k + 1) * m].copy_from_slice(&ut_full[k * m..(k + 1) * m]);
            }
            // Vt_scaled[r x n] = Ut_r[r x m] @ W[m x n]
            let d_ut = GpuBuf::from_slice(&ut_r);
            let d_vt = GpuBuf::<f32>::alloc(r * n);
            self.sgemm_rm(false, false, r, n, m, 1.0, &d_ut, &d_w, 0.0, &d_vt);
            let mut vt_r = vec![0.0f32; r * n];
            d_vt.copy_to_host(&mut vt_r);

            for k in 0..r {
                if s_r[k] > 1e-7 {
                    let inv = 1.0 / s_r[k];
                    for j in 0..n {
                        vt_r[k * n + j] *= inv;
                    }
                } else {
                    for j in 0..n {
                        vt_r[k * n + j] = 0.0;
                    }
                }
            }
            // Transpose Ut_r[r x m] -> U_r[m x r]
            let mut u_r = vec![0.0f32; m * r];
            for k in 0..r {
                for i in 0..m {
                    u_r[i * r + k] = ut_r[k * m + i];
                }
            }
            (u_r, s_r, vt_r)
        } else {
            // S = W^T @ W [n x n]
            let d_gram = GpuBuf::<f32>::alloc(n * n);
            self.sgemm_rm(true, false, n, n, m, 1.0, &d_w, &d_w, 0.0, &d_gram);
            let mut gram_h = vec![0.0f32; n * n];
            d_gram.copy_to_host(&mut gram_h);
            let (evals, vt_full) = self.syevd_desc(&gram_h, n);

            let mut s_r = vec![0.0f32; r];
            let mut vt_r = vec![0.0f32; r * n];
            for k in 0..r {
                s_r[k] = evals[k].max(0.0).sqrt();
                vt_r[k * n..(k + 1) * n].copy_from_slice(&vt_full[k * n..(k + 1) * n]);
            }
            // U_scaled[m x r] = W[m x n] @ Vt_r^T[n x r]
            let d_vt = GpuBuf::from_slice(&vt_r);
            let d_u = GpuBuf::<f32>::alloc(m * r);
            self.sgemm_rm(false, true, m, r, n, 1.0, &d_w, &d_vt, 0.0, &d_u);
            let mut u_r = vec![0.0f32; m * r];
            d_u.copy_to_host(&mut u_r);

            for i in 0..m {
                for k in 0..r {
                    if s_r[k] > 1e-7 {
                        u_r[i * r + k] /= s_r[k];
                    } else {
                        u_r[i * r + k] = 0.0;
                    }
                }
            }
            (u_r, s_r, vt_r)
        }
    }

    /// Reconstruct W_hat[m x n] = (U_r * diag(S_r)) @ Vt_r on GPU.
    pub fn reconstruct_svd(&self, u_r: &[f32], s_r: &[f32], vt_r: &[f32], m: usize, n: usize, r: usize) -> Vec<f32> {
        let mut us = vec![0.0f32; m * r];
        for i in 0..m {
            for k in 0..r {
                us[i * r + k] = u_r[i * r + k] * s_r[k];
            }
        }
        let d_us = GpuBuf::from_slice(&us);
        let d_vt = GpuBuf::from_slice(vt_r);
        let d_out = GpuBuf::<f32>::alloc(m * n);
        self.sgemm_rm(false, false, m, n, r, 1.0, &d_us, &d_vt, 0.0, &d_out);
        let mut out = vec![0.0f32; m * n];
        d_out.copy_to_host(&mut out);
        out
    }

    fn self_test(&self) {
        // Test SGEMM: [2x3] @ [3x2]
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let da = GpuBuf::from_slice(&a);
        let db = GpuBuf::from_slice(&b);
        let dc = GpuBuf::<f32>::alloc(4);
        self.sgemm_rm(false, false, 2, 2, 3, 1.0, &da, &db, 0.0, &dc);
        let mut c = vec![0.0; 4];
        dc.copy_to_host(&mut c);
        let exp = [58.0, 64.0, 139.0, 154.0];
        for i in 0..4 {
            assert!((c[i] - exp[i]).abs() < 1e-4, "SGEMM self-test failed: {c:?} != {exp:?}");
        }

        // Test truncated_svd exact reconstruction on 3x4 and 4x3
        let w = vec![
            1.0, 2.0, 0.5, -1.0,
            -0.5, 3.0, 2.0, 0.25,
            2.0, -1.0, 1.5, 4.0,
        ];
        let (u, s, vt) = self.truncated_svd(&w, 3, 4, 3);
        let w_hat = self.reconstruct_svd(&u, &s, &vt, 3, 4, 3);
        for i in 0..w.len() {
            assert!((w[i] - w_hat[i]).abs() < 1e-3, "SVD 3x4 self-test failed at {i}: {} vs {}", w[i], w_hat[i]);
        }
        let (u2, s2, vt2) = self.truncated_svd(&w, 4, 3, 3);
        let w_hat2 = self.reconstruct_svd(&u2, &s2, &vt2, 4, 3, 3);
        for i in 0..w.len() {
            assert!((w[i] - w_hat2[i]).abs() < 1e-3, "SVD 4x3 self-test failed at {i}: {} vs {}", w[i], w_hat2[i]);
        }
    }
}

impl Drop for GpuCtx {
    fn drop(&mut self) {
        unsafe {
            if !self.cusolver.is_null() {
                let _ = cusolverDnDestroy(self.cusolver);
            }
            if !self.cublas.is_null() {
                let _ = cublasDestroy_v2(self.cublas);
            }
        }
    }
}
