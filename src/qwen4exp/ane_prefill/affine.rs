//! Compile the directory loader's normalized MLX views directly to FP16.
//! These weights already have the graph's head order. GGUF's value-head
//! permutation here would silently change both GDN projections.

use anyhow::{Result, ensure};
use half::{bf16, f16};
use rayon::prelude::*;

use super::CompiledLayerHwx;
use crate::ane_hwx::{WeightMatrix, compile_linear_fp16, compile_swiglu_ffn};
use crate::tensor::DType;
use crate::weights::{LinearWeights, MlpWeights};

/// Borrow the backing slices only while the load thread owns the idle model.
/// The Vulkan handles themselves need never cross into the compiler pool.
struct Matrix<'a> {
    codes: &'a [u8],
    scales: &'a [bf16],
    biases: &'a [bf16],
    k: usize,
    n: usize,
    group: usize,
    bits: usize,
}

impl<'a> Matrix<'a> {
    fn new(linear: &'a LinearWeights, n: usize, k: usize) -> Result<Self> {
        let w = linear.affine()?;
        ensure!(
            w.codes.dtype() == DType::U32
                && w.scales.dtype() == DType::BF16
                && w.biases.dtype() == DType::BF16
                && w.codes.buffer().is_mapped()
                && w.scales.buffer().is_mapped()
                && w.biases.buffer().is_mapped()
                && matches!(w.bits, 4 | 8)
                && w.codes.shape().len() == 2
                && w.in_features() == k
                && w.out_features() >= n,
            "unsupported affine ANE matrix [{n}, {k}]"
        );
        // GDN's fused stack ends in A and B. Keep those small projections on
        // the GPU and expose just the contiguous QKV and Z rows to the ANE.
        let group = w.group_size;
        ensure!(
            group >= 128 / w.bits
                && group.is_power_of_two()
                && k.is_multiple_of(group)
                && w.scales.shape() == [w.out_features(), k / group]
                && w.biases.shape() == w.scales.shape(),
            "invalid affine ANE group {group}"
        );
        let len = checked_elements(n, k)?;
        let params = len / group;
        let scales = bytemuck::try_cast_slice(w.scales.contents())
            .map_err(|_| anyhow::anyhow!("unaligned affine scales"))?;
        let biases = bytemuck::try_cast_slice(w.biases.contents())
            .map_err(|_| anyhow::anyhow!("unaligned affine biases"))?;
        let codes = w.codes.contents();
        let bytes = len / (8 / w.bits);
        ensure!(
            codes.len() >= bytes && scales.len() >= params && biases.len() >= params,
            "truncated affine ANE weights"
        );
        Ok(Self {
            codes: &codes[..bytes],
            scales: &scales[..params],
            biases: &biases[..params],
            n,
            k,
            bits: w.bits,
            group,
        })
    }

    fn pack(&self) -> Result<Vec<u16>> {
        let len = checked_elements(self.n, self.k)?;
        ensure!(
            matches!(self.bits, 4 | 8)
                && self.group >= 128 / self.bits
                && self.group.is_power_of_two()
                && self.k.is_multiple_of(self.group)
                && self.codes.len() == len / (8 / self.bits)
                && self.scales.len() == len / self.group
                && self.biases.len() == self.scales.len(),
            "invalid affine ANE layout"
        );
        let mut out = vec![0u16; len];
        let packed = self.group / (8 / self.bits);
        out.par_chunks_exact_mut(self.group).enumerate().try_for_each(|(i, dst)| {
            let src = &self.codes[i * packed..(i + 1) * packed];
            let (s, b) = (self.scales[i].to_f32(), self.biases[i].to_f32());
            // Match quant_common.glsl's round-to-nearest-even BF16 staging
            // before encoding the half. Reject weights that overflow FP16.
            let weight = |q: u8| {
                let w = bf16::from_f32(s * f32::from(q) + b);
                f16::from_f32(w.to_f32()).to_bits()
            };
            if self.bits == 8 {
                for (d, &q) in dst.iter_mut().zip(src) {
                    *d = weight(q);
                }
            } else {
                for (d, &pair) in dst.chunks_exact_mut(2).zip(src) {
                    d[0] = weight(pair & 15);
                    d[1] = weight(pair >> 4);
                }
            }
            ensure!(dst.iter().all(|v| v & 0x7c00 != 0x7c00), "non-finite ANE weight");
            Ok::<_, anyhow::Error>(())
        })?;
        Ok(out)
    }

    fn linear(&self, chip: u32, m: usize) -> Result<(Vec<u8>, usize, usize)> {
        let hwx = compile_linear_fp16(chip, m, self.k, self.n, &self.pack()?, None)?;
        Ok((hwx.hwx, self.k, self.n))
    }
}

/// MemAvailable describes the host. A cgroup can run out of memory while
/// the host still has room for every program. Check every visible v2 limit
/// after the weights are resident, before allocating optional ANE buffers.
/// Count charged file cache conservatively since imported pages can be pinned.
pub(crate) fn affine_available_memory(host: u64) -> u64 {
    let Ok(membership) = std::fs::read_to_string("/proc/self/cgroup") else {
        return host;
    };
    cgroup_headroom(&membership, |path| std::fs::read_to_string(path).ok())
        .map_or(host, |free| host.min(free))
}

fn cgroup_headroom(
    membership: &str,
    read: impl Fn(&std::path::Path) -> Option<String>,
) -> Option<u64> {
    use std::path::{Component, Path};

    let relative = membership.lines().find_map(|s| s.strip_prefix("0::/"))?;
    let path = Path::new(relative);
    if !path.components().all(|c| matches!(c, Component::Normal(_))) {
        return None;
    }
    path.ancestors()
        .filter_map(|ancestor| {
            let dir = Path::new("/sys/fs/cgroup").join(ancestor);
            let max = read(&dir.join("memory.max"))?.trim().parse::<u64>().ok()?;
            let current = read(&dir.join("memory.current"))?.trim().parse().ok()?;
            Some(max.saturating_sub(current))
        })
        .min()
}

/// Keep the directory planner's 5 GiB scratch reserve and an additional
/// 512 MiB for one layer of transient compiler buffers. Available memory
/// already excludes the model's committed allocations.
pub(crate) fn affine_ane_budget(
    limit: u64,
    allocated: u64,
    available: u64,
    session: u64,
) -> u64 {
    limit
        .saturating_sub(allocated)
        .min(available)
        .saturating_sub(session)
        .saturating_sub((5 << 30) + (512 << 20))
        .min(4 << 30)
}

pub(super) fn valid_width(m: usize) -> bool {
    (32..=2048).contains(&m) && m.is_multiple_of(32)
}

fn checked_elements(n: usize, k: usize) -> Result<usize> {
    // At most a 64 MiB FP16 matrix. This covers the 12,288 x 2,048
    // projection while bounding the temporary compiler allocations.
    ensure!(
        (1..=16384).contains(&n) && (1..=16384).contains(&k) && n * k <= 1 << 25,
        "affine ANE matrix too large or empty [{n}, {k}]"
    );
    Ok(n * k)
}

pub(crate) struct AffineLayer<'a> {
    input: Matrix<'a>,
    output: Matrix<'a>,
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
}

impl<'a> AffineLayer<'a> {
    pub(crate) fn new(
        input: &'a LinearWeights,
        rows: usize,
        output: &'a LinearWeights,
        shared: &'a MlpWeights,
        hidden: usize,
        inner: usize,
        ff: usize,
    ) -> Result<Self> {
        Ok(Self {
            input: Matrix::new(input, rows, hidden)?,
            output: Matrix::new(output, hidden, inner)?,
            gate: Matrix::new(&shared.gate_proj, ff, hidden)?,
            up: Matrix::new(&shared.up_proj, ff, hidden)?,
            down: Matrix::new(&shared.down_proj, hidden, ff)?,
        })
    }

    fn shared(&self, chip: u32, m: usize) -> Result<Vec<u8>> {
        let gate = self.gate.pack()?;
        let up = self.up.pack()?;
        let down = self.down.pack()?;
        let fp16 = |weights| WeightMatrix::Fp16 { weights, bias: None };
        Ok(compile_swiglu_ffn(
            chip,
            m,
            self.gate.k,
            self.gate.n,
            fp16(&gate),
            fp16(&up),
            fp16(&down),
        )?
        .hwx)
    }

    pub(super) fn compile(
        &self,
        il: usize,
        chip: u32,
        mixer: Option<usize>,
        shared: Option<usize>,
    ) -> CompiledLayerHwx {
        let skipped = |role: &str, e: &anyhow::Error| {
            eprintln!("qwen4 ane: layer {il} {role} stays on GPU ({e:#})");
        };
        CompiledLayerHwx {
            il,
            mixer_in: mixer.and_then(|m| {
                self.input.linear(chip, m).inspect_err(|e| skipped("mixer_in", e)).ok()
            }),
            mixer_out: mixer.and_then(|m| {
                self.output
                    .linear(chip, m)
                    .inspect_err(|e| skipped("mixer_out", e))
                    .ok()
            }),
            shared_ffn: shared.and_then(|m| {
                self.shared(chip, m).inspect_err(|e| skipped("shared_ffn", e)).ok()
            }),
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/qwen4_ane_affine.rs"]
mod tests;
