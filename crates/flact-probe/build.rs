use std::env;
use std::path::PathBuf;

fn find_cuda_lib_dir() -> PathBuf {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(val) = env::var(var) {
            let root = PathBuf::from(val);
            if root.join("lib64").is_dir() {
                return root.join("lib64");
            }
            if root.join("lib").is_dir() {
                return root.join("lib");
            }
        }
    }
    for root in ["/opt/cuda", "/usr/local/cuda"] {
        let p = PathBuf::from(root).join("lib64");
        if p.is_dir() {
            return p;
        }
    }
    PathBuf::from("/usr/local/cuda/lib64")
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    let lib_dir = find_cuda_lib_dir();
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cusolver");
}
