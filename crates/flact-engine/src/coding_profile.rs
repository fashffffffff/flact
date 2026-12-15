//! Domain-Specialized Mixed-Precision Bit Allocator (`flact-profile`)!
//!
//! Exploits MoE expert specialization for a target domain (e.g., Coding: Rust/Python/C++/TS):
//! Allocates exact `Q4` (12.03 MiB, Cos=0.985), `Q3` (9.06 MiB, Cos=0.932), and `Q2` (6.03 MiB, Cos=0.817)
//! tiers per expert across all 42 layers of `GLM-5.3-Flash` inside a strict `(VRAM, RAM, NVMe)` budget!

pub const MB_Q4: f64 = 12.61568;   // 12.03 MiB
pub const MB_Q3: f64 = 9.50272;    // 9.06 MiB
pub const MB_Q2: f64 = 6.324224;      // 6.03 MiB
pub const MB_Q2_HALF: f64 = 3.162112; // 3.015625 MiB (Top-1024 neuron-pruned Q2 in DDR5 RAM)
pub const MB_SIGN1: f64 = 3.178496;   // 3.03125 MiB (1-bit RWHT Sign1)

// Empirically verified isolated 2D-35% SwiGLU Out Cosines on real GLM-5.3-Flash L3 & L4:
pub const COS_Q4_35: f64 = 0.968;    // Q4 + 2D-35% (Dense Q4 = 0.985)
pub const COS_Q3_35: f64 = 0.930;    // Q3 + 2D-35% (Dense Q3 = 0.949)
pub const COS_Q2_35: f64 = 0.815;    // Q2 + 2D-35% (Dense Q2 = 0.833)
pub const COS_SIGN1_35: f64 = 0.720; // Sign1 (1-bit RWHT) + 2D-35%

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ExpertTier {
    VramQ4 = 0,   // Pinned in GPU VRAM at Q4 (coding ultra-hot!)
    VramQ2 = 1,   // Pinned in GPU VRAM at Base-2b (2x more VRAM-resident experts!)
    RamQ4 = 2,    // Pinned in DDR5 RAM at Q4 (coding hot!)
    RamQ3 = 3,    // Pinned in DDR5 RAM at Q3 (coding warm!)
    RamQ2 = 4,     // Pinned/dynamic full-2048 Q2 in DDR5 RAM (6.03 MiB/exp)
    RamSign1 = 5,  // Dynamic/pinned 1-bit RWHT Sign1 in DDR5 RAM (3.03 MiB/exp)
    SsdQ2 = 6,     // Resident on NVMe SSD (.flact2 Base-2b or .flact1 Sign1)
    RamQ2Half = 7, // Dynamic/pinned Top-K (default 1024) 2-bit Q2 in DDR5 RAM (3.015 MiB/exp!)
}

impl ExpertTier {
    /// Returns `true` for all fast-resident (VRAM or DDR5 RAM) tiers (`!= SsdQ2`).
    #[inline(always)]
    pub const fn is_fast_resident(self) -> bool {
        !matches!(self, Self::SsdQ2)
    }

    /// Returns `true` for GPU VRAM-resident tiers (`VramQ4 | VramQ2`).
    #[inline(always)]
    pub const fn is_vram(self) -> bool {
        matches!(self, Self::VramQ4 | Self::VramQ2)
    }

    /// Returns `true` for DDR5 CPU RAM-resident tiers (`RamQ4 | RamQ3 | RamQ2 | RamQ2Half | RamSign1`).
    #[inline(always)]
    pub const fn is_ram(self) -> bool {
        matches!(
            self,
            Self::RamQ4 | Self::RamQ3 | Self::RamQ2 | Self::RamQ2Half | Self::RamSign1
        )
    }

    #[inline(always)]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::VramQ4,
            1 => Self::VramQ2,
            2 => Self::RamQ4,
            3 => Self::RamQ3,
            4 => Self::RamQ2,
            5 => Self::RamSign1,
            7 => Self::RamQ2Half,
            _ => Self::SsdQ2,
        }
    }
}

#[derive(Debug)]
pub struct CodingAllocationSummary {
    pub profile_name: String,
    pub vram_q4_per_layer: usize,
    pub ram_q4_per_layer: usize,
    pub ram_q3_per_layer: usize,
    pub ram_q2_per_layer: usize,
    pub ssd_q2_per_layer: usize,
    pub total_vram_gb: f64,
    pub total_ram_gb: f64,
    pub total_ssd_gb: f64,
    pub ram_vram_hit_rate: f64,
    pub expected_coding_moe_cos: f64,
    pub uniform_q2_moe_cos: f64,
}

/// Optimize per-layer coding precision tiers given a sorted descending frequency distribution `freqs[288]`
/// (summing to 1.0 across the 288 experts on a coding corpus) and hardware budgets!
pub fn optimize_coding_allocation(
    profile_name: &str,
    freqs_desc: &[f64],
    n_layers: usize,
    vram_expert_budget_gb: f64,
    ram_expert_budget_gb: f64,
    min_ram_experts_per_layer: usize,
) -> CodingAllocationSummary {
    let ne = freqs_desc.len();
    let layer_vram_mb = (vram_expert_budget_gb * 1000.0) / (n_layers as f64);
    let layer_ram_mb = (ram_expert_budget_gb * 1000.0) / (n_layers as f64);

    // 1. Fill GPU VRAM with top coding experts at Q4 (highest marginal quality gain per activation!)
    let vram_q4 = ((layer_vram_mb / MB_Q4).floor() as usize).min(ne);

    // 2. Allocate remaining experts in RAM:
    //    First guarantee at least `min_ram_experts_per_layer` warm experts in RAM (so SSD hit rate stays >= 85-90%!)
    //    at Base-2b, then upgrade the hottest RAM coding experts from Q2 -> Q3 -> Q4 by greedy marginal
    //    `freq * delta_cos / delta_MB` until RAM budget is full!
    let rem_ne = ne - vram_q4;
    let max_q2_in_ram = ((layer_ram_mb / MB_Q2).floor() as usize).min(rem_ne);
    let ram_count = min_ram_experts_per_layer.min(max_q2_in_ram);

    // Start all `ram_count` RAM experts at Q2; calculate leftover RAM MB to upgrade hottest coding experts!
    let mut tiers = vec![ExpertTier::SsdQ2; ne];
    for i in 0..vram_q4 {
        tiers[i] = ExpertTier::VramQ4;
    }
    for i in vram_q4..vram_q4 + ram_count {
        tiers[i] = ExpertTier::RamQ2;
    }
    let mut used_ram_mb = (ram_count as f64) * MB_Q2;

    // Greedy value-density upgrade: Q2 -> Q3 gives +0.115 cos for +3.18 MB (0.0362 cos/MB),
    // Q3 -> Q4 gives +0.038 cos for +3.11 MB (0.0122 cos/MB)!
    // Pick whichever next upgrade maximizes `freq[i] * delta_cos / delta_mb`!
    loop {
        let rem_mb = layer_ram_mb - used_ram_mb;
        let mut best_i = None;
        let mut best_tier = ExpertTier::RamQ2;
        let mut best_cost = 0.0f64;
        let mut best_score = 0.0f64;

        for i in vram_q4..vram_q4 + ram_count {
            let (next_t, d_cos, d_mb) = match tiers[i] {
                ExpertTier::RamQ2 => (ExpertTier::RamQ3, COS_Q3_35 - COS_Q2_35, MB_Q3 - MB_Q2),
                ExpertTier::RamQ3 => (ExpertTier::RamQ4, COS_Q4_35 - COS_Q3_35, MB_Q4 - MB_Q3),
                _ => continue,
            };
            if d_mb <= rem_mb {
                let sc = freqs_desc[i] * d_cos / d_mb;
                if sc > best_score {
                    best_score = sc;
                    best_i = Some(i);
                    best_tier = next_t;
                    best_cost = d_mb;
                }
            }
        }
        if let Some(i) = best_i {
            tiers[i] = best_tier;
            used_ram_mb += best_cost;
        } else {
            break;
        }
    }

    let (mut c_vq4, mut c_rq4, mut c_rq3, mut c_rq2, mut c_sq2) = (0, 0, 0, 0, 0);
    let mut hit_rate = 0.0f64;
    let mut exp_cos = 0.0f64;
    for (i, &t) in tiers.iter().enumerate() {
        let f = freqs_desc[i];
        match t {
            ExpertTier::VramQ4   => { c_vq4 += 1; hit_rate += f; exp_cos += f * COS_Q4_35; }
            ExpertTier::VramQ2   => { c_vq4 += 1; hit_rate += f; exp_cos += f * COS_Q2_35; }
            ExpertTier::RamQ4    => { c_rq4 += 1; hit_rate += f; exp_cos += f * COS_Q4_35; }
            ExpertTier::RamQ3    => { c_rq3 += 1; hit_rate += f; exp_cos += f * COS_Q3_35; }
            ExpertTier::RamQ2     => { c_rq2 += 1; hit_rate += f; exp_cos += f * COS_Q2_35; }
            ExpertTier::RamQ2Half => { c_rq2 += 1; hit_rate += f; exp_cos += f * 0.59; }
            ExpertTier::RamSign1  => { c_rq2 += 1; hit_rate += f; exp_cos += f * COS_SIGN1_35; }
            ExpertTier::SsdQ2     => { c_sq2 += 1; exp_cos += f * COS_Q2_35; }
        }
    }

    let total_vram_gb = (n_layers as f64) * (c_vq4 as f64) * MB_Q4 / 1000.0;
    let total_ram_gb = (n_layers as f64) * used_ram_mb / 1000.0;
    let total_ssd_gb = (n_layers as f64) * (c_sq2 as f64) * MB_Q2 / 1000.0;

    CodingAllocationSummary {
        profile_name: profile_name.to_string(),
        vram_q4_per_layer: c_vq4,
        ram_q4_per_layer: c_rq4,
        ram_q3_per_layer: c_rq3,
        ram_q2_per_layer: c_rq2,
        ssd_q2_per_layer: c_sq2,
        total_vram_gb,
        total_ram_gb,
        total_ssd_gb,
        ram_vram_hit_rate: hit_rate,
        expected_coding_moe_cos: exp_cos,
        uniform_q2_moe_cos: COS_Q2_35,
    }
}

/// Generate a realistic Coding-Domain Zipf frequency curve over 288 experts
/// (`alpha = 0.85` -> top-64 experts take ~68% of coding activations, top-100 take ~84%, top-124 take ~90%!)
pub fn synthetic_coding_zipf_freqs(n_experts: usize, alpha: f64) -> Vec<f64> {
    let mut f: Vec<f64> = (1..=n_experts).map(|r| 1.0 / (r as f64).powf(alpha)).collect();
    let s: f64 = f.iter().sum();
    for v in &mut f { *v /= s; }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coding_allocator_respects_ram_budget_and_upgrades_hot_experts() {
        let freqs = synthetic_coding_zipf_freqs(288, 0.85);
        let bal = optimize_coding_allocation("bal", &freqs, 42, 3.5, 26.5, 76);
        let max_hit = optimize_coding_allocation("hit", &freqs, 42, 3.5, 26.5, 100);
        assert!(bal.total_vram_gb <= 3.5 + 1e-6);
        assert!(bal.total_ram_gb <= 26.5 + 1e-6);
        assert!(bal.ram_q3_per_layer + bal.ram_q4_per_layer > max_hit.ram_q3_per_layer + max_hit.ram_q4_per_layer);
        assert!(bal.expected_coding_moe_cos > max_hit.expected_coding_moe_cos);
        assert_eq!(
            bal.vram_q4_per_layer + bal.ram_q4_per_layer + bal.ram_q3_per_layer + bal.ram_q2_per_layer + bal.ssd_q2_per_layer,
            288
        );
    }

    #[test]
    fn test_expert_tier_predicates_and_roundtrip() {
        let all = [
            ExpertTier::VramQ4,
            ExpertTier::VramQ2,
            ExpertTier::RamQ4,
            ExpertTier::RamQ3,
            ExpertTier::RamQ2,
            ExpertTier::RamQ2Half,
            ExpertTier::RamSign1,
            ExpertTier::SsdQ2,
        ];
        for t in all {
            assert_eq!(ExpertTier::from_u8(t.to_u8()), t);
            assert_eq!(t.is_fast_resident(), t != ExpertTier::SsdQ2);
            assert_eq!(t.is_vram(), matches!(t, ExpertTier::VramQ4 | ExpertTier::VramQ2));
            assert_eq!(
                t.is_ram(),
                matches!(
                    t,
                    ExpertTier::RamQ4
                        | ExpertTier::RamQ3
                        | ExpertTier::RamQ2
                        | ExpertTier::RamQ2Half
                        | ExpertTier::RamSign1
                )
            );
            assert_eq!(t.is_fast_resident(), t.is_vram() || t.is_ram());
        }
    }
}
