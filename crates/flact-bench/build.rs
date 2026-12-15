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
    println!("cargo:rerun-if-env-changed=FLACT_CUDA_ARCH");
    println!("cargo:rerun-if-changed=src/e8p_gpu.cu");
    println!("cargo:rerun-if-changed=src/q2_gpu.cu");
    println!("cargo:rerun-if-changed=src/prog23_gpu.cu");
    println!("cargo:rerun-if-changed=src/tier4_gpu.cu");

    let (nvcc, cuda_lib_dir) = find_cuda_toolkit()
        .expect("CUDA toolkit (nvcc) not found; set CUDA_HOME or install CUDA to build flact-bench");
    let cuda_arch = env::var("FLACT_CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());
    let arch_flag = format!("-arch={cuda_arch}");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj1 = out_dir.join("e8p_gpu.o");
    let obj2 = out_dir.join("q2_gpu.o");
    let obj3 = out_dir.join("prog23_gpu.o");
    let obj4 = out_dir.join("tier4_gpu.o");
    let lib_path = out_dir.join("libflact_gpu.a");

    for (src, obj) in [
        ("src/e8p_gpu.cu", &obj1),
        ("src/q2_gpu.cu", &obj2),
        ("src/prog23_gpu.cu", &obj3),
        ("src/tier4_gpu.cu", &obj4),
    ] {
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
                obj.to_str().unwrap(),
            ])
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke {}: {e}", nvcc.display()));
        assert!(status.success(), "nvcc compilation of {src} failed");
    }

    let ar_status = Command::new("ar")
        .args([
            "rcs",
            lib_path.to_str().unwrap(),
            obj1.to_str().unwrap(),
            obj2.to_str().unwrap(),
            obj3.to_str().unwrap(),
            obj4.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=flact_gpu");
    println!("cargo:rustc-link-search=native={}", cuda_lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
