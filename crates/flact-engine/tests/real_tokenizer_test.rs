use flact_engine::tokenizer::{Glm5Tokenizer, ReasoningEffort, TOKEN_ASSISTANT, TOKEN_GMASK, TOKEN_SOP, TOKEN_THINK_START, TOKEN_USER};
use std::path::Path;
use std::time::Instant;

#[test]
fn test_real_glm53_tokenizer_on_disk() {
    let model_dir = std::env::var("FLACT_GLM53_MODEL_DIR")
        .unwrap_or_else(|_| "/mnt/flact/models/GLM-5.3-Flash".to_string());
    let dir = Path::new(&model_dir);
    if !dir.join("tokenizer.json").exists() {
        eprintln!("skipping real_glm53_tokenizer_on_disk: model dir not present");
        return;
    }

    let t0 = Instant::now();
    let tok = Glm5Tokenizer::load(dir).expect("load real GLM-5.3-Flash tokenizer");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("Loaded real GLM-5.3-Flash tokenizer in {load_ms:.1} ms");

    let samples = [
        "Привет! Напиши быстрый CUDA-кернел на Rust/C++ для GLM-5.3-Flash MoE.",
        "fn main() {\n    let xs: Vec<u32> = (0..1024).map(|i| i * i + 1).collect();\n    println!(\"{:?}\", &xs[..8]);\n}\n",
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])\n",
        "Mixed emoji & Unicode: 🚀 🦀 αβγ 漢字 — 1234567890 != 0xDEAD_BEEF",
    ];

    for (i, s) in samples.iter().enumerate() {
        let t1 = Instant::now();
        let ids = tok.encode(s);
        let enc_us = t1.elapsed().as_secs_f64() * 1e6;
        let dec = tok.decode(&ids);
        assert_eq!(&dec, s, "round-trip mismatch on sample {i}");
        println!("  sample {i}: {} bytes -> {} tokens in {enc_us:.0} us (round-trip EXACT)", s.len(), ids.len());
    }

    let prompt_ids = tok.format_coding_prompt_with_effort(
        "Ты эксперт по Rust и CUDA.",
        "Оптимизируй AVX-VNNI цикл для Q4 квантования.",
        ReasoningEffort::High,
    );
    assert_eq!(prompt_ids[0], TOKEN_GMASK);
    assert_eq!(prompt_ids[1], TOKEN_SOP);
    assert!(prompt_ids.contains(&TOKEN_USER));
    assert!(prompt_ids.contains(&TOKEN_ASSISTANT));
    assert_eq!(*prompt_ids.last().unwrap(), TOKEN_THINK_START);
    assert!(tok.is_eos(154_820));
    assert!(tok.is_eos(154_827));
    assert!(tok.is_eos(154_829));
    println!("  coding prompt formatted: {} tokens, special markers verified!", prompt_ids.len());
}
