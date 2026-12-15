use std::env;
use std::path::PathBuf;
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
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-changed=src/probe_gpu.cu");
    let (nvcc, cuda_lib_dir) = find_cuda_toolkit()
        .expect("CUDA toolkit (nvcc) not found; set CUDA_HOME or install CUDA to build flact-autotune");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out_dir.join("probe_gpu.o");
    let lib = out_dir.join("libflact_probe_gpu.a");

    let status = Command::new(&nvcc)
        .args(["-O3", "-Xcompiler", "-fPIC", "-c", "src/probe_gpu.cu", "-o", obj.to_str().unwrap()])
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke {}: {e}", nvcc.display()));
    assert!(status.success(), "nvcc failed");

    let ar = Command::new("ar")
        .args(["rcs", lib.to_str().unwrap(), obj.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar");
    assert!(ar.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=flact_probe_gpu");
    println!("cargo:rustc-link-search=native={}", cuda_lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
