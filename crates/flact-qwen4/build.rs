use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cuda_toolkit() -> Option<(PathBuf, PathBuf)> {
    let mut roots: Vec<PathBuf> = Vec::new();
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(val) = env::var(var) {
            if !val.trim().is_empty() {
                roots.push(PathBuf::from(val));
            }
        }
    }
    roots.push(PathBuf::from("/opt/cuda"));
    roots.push(PathBuf::from("/usr/local/cuda"));
    if let Ok(path_env) = env::var("PATH") {
        for dir in env::split_paths(&path_env) {
            if dir.join("nvcc").is_file() {
                if let Some(parent) = dir.parent() {
                    roots.push(parent.to_path_buf());
                }
            }
        }
    }
    for root in roots {
        let nvcc = root.join("bin").join("nvcc");
        if nvcc.is_file() {
            let lib64 = if root.join("lib64").is_dir() {
                root.join("lib64")
            } else {
                root.join("lib")
            };
            return Some((nvcc, lib64));
        }
    }
    None
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(flact_cuda)");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=FLACT_CUDA_ARCH");
    println!("cargo:rerun-if-changed=src/gpu/qwen4_gpu.cu");
    println!("cargo:rerun-if-changed=src/gpu/qwen4_moe_fast.cu");
    println!("cargo:rerun-if-changed=src/gpu/qwen4_live_ops.cu");
    println!("cargo:rerun-if-changed=src/gpu/qwen4_prefill.cu");

    let Some((nvcc, cuda_lib_dir)) = find_cuda_toolkit() else {
        return;
    };
    let cuda_arch = env::var("FLACT_CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());
    let arch_flag = format!("-arch={cuda_arch}");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let lib_path = out_dir.join("libflact_qwen4_gpu.a");
    let sources = [
        ("src/gpu/qwen4_gpu.cu", out_dir.join("qwen4_gpu.o")),
        ("src/gpu/qwen4_moe_fast.cu", out_dir.join("qwen4_moe_fast.o")),
        ("src/gpu/qwen4_live_ops.cu", out_dir.join("qwen4_live_ops.o")),
        ("src/gpu/qwen4_prefill.cu", out_dir.join("qwen4_prefill.o")),
    ];

    let mut obj_paths: Vec<String> = Vec::with_capacity(sources.len());
    for (src, obj_path) in &sources {
        if !Path::new(src).exists() {
            panic!("CUDA source missing: {src}");
        }
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-std=c++17",
                &arch_flag,
                "--use_fast_math",
                "-Xcompiler",
                "-fPIC",
                "-c",
                src,
                "-o",
                obj_path.to_str().expect("non-UTF-8 obj_path"),
            ])
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke {}: {e}", nvcc.display()));
        assert!(status.success(), "nvcc compilation of {src} failed");
        obj_paths.push(obj_path.to_str().expect("non-UTF-8 obj_path").to_string());
    }

    let mut ar_cmd = Command::new("ar");
    ar_cmd.args(["rcs", lib_path.to_str().expect("non-UTF-8 lib_path")]);
    for obj in &obj_paths {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd.status().expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed to archive libflact_qwen4_gpu.a");

    println!("cargo:rustc-cfg=flact_cuda");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static:+whole-archive=flact_qwen4_gpu");
    println!("cargo:rustc-link-search=native={}", cuda_lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
