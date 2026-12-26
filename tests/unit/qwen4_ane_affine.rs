//! CPU-only checks of the affine directory path and real H17 compiler shapes.

use super::*;
use crate::ane_hwx::{
    pack_fp16_surface, surface_alloc_bytes, surface_row_stride, unpack_fp16_surface,
};

#[test]
fn affine_fp16_matches_borealis_dequant_and_row_major_matmul() -> Result<()> {
    for (bits, group) in [(4, 64), (8, 64), (8, 128)] {
        let (n, k) = (7, 256);
        let codes: Vec<_> =
            (0..n * k * bits / 8).map(|i| (i * 193 + 21) as u8).collect();
        let scales: Vec<_> = (0..n * k / group)
            .map(|i| bf16::from_f32((i + 1) as f32 * 0.00033))
            .collect();
        let biases: Vec<_> =
            (0..n * k / group).map(|i| bf16::from_f32(-(i as f32) * 0.0031)).collect();
        let matrix = Matrix {
            codes: &codes,
            scales: &scales,
            biases: &biases,
            k,
            n,
            group,
            bits,
        };
        let packed = matrix.pack()?;
        let words: Vec<_> = codes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let x: Vec<_> = (0..k).map(|j| (j % 7) as f32 - 3.0).collect();
        for row in 0..n {
            let mut reference = 0.0;
            let mut result = 0.0;
            for (col, &a) in x.iter().enumerate() {
                let i = row * k + col;
                let q = (words[i * bits / 32] >> (i * bits % 32)) & ((1 << bits) - 1);
                let w =
                    scales[i / group].to_f32() * q as f32 + biases[i / group].to_f32();
                let u = w.to_bits();
                let rounded = f32::from_bits(
                    (u.wrapping_add(0x7fff + ((u >> 16) & 1))) & 0xffff0000,
                );
                assert_eq!(packed[i], f16::from_f32(rounded).to_bits());
                reference += a * rounded;
                result += a * f16::from_bits(packed[i]).to_f32();
            }
            assert_eq!(reference, result);
        }
    }
    Ok(())
}

#[test]
fn malformed_layouts_overflow_and_memory_pressure_decline_offload() {
    let scales = [bf16::ONE];
    let mut m = Matrix {
        codes: &[0; 16],
        scales: &scales,
        biases: &scales,
        k: 16,
        n: 1,
        group: 16,
        bits: 8,
    };
    assert!(m.pack().is_ok());
    m.scales = &[bf16::NAN];
    assert!(m.pack().is_err());
    m.scales = &scales;
    m.codes = &[1; 15];
    assert!(m.pack().is_err());
    m.group = 0;
    assert!(m.pack().is_err());
    assert!(checked_elements(usize::MAX, 2048).is_err());
    assert!(checked_elements(16384, 4096).is_err());
    assert!(checked_elements(12288, 2048).is_ok());
    for w in [0, 31, 33, 2049, usize::MAX] {
        assert!(!valid_width(w));
    }
    for w in [32, 512, 1024, 2048] {
        assert!(valid_width(w));
    }
    let gb = 1u64 << 30;
    assert_eq!(affine_ane_budget(48 * gb, 33 * gb, 16 * gb, gb), 4 * gb);
    assert_eq!(affine_ane_budget(48 * gb, 33 * gb, 7 * gb, gb), gb / 2);
    assert_eq!(affine_ane_budget(40 * gb, 33 * gb, 20 * gb, gb), gb / 2);
    assert_eq!(affine_ane_budget(0, 33 * gb, 20 * gb, u64::MAX), 0);
}

#[test]
fn affine_headroom_observes_parent_and_exhausted_cgroups() {
    let read = |path: &std::path::Path| {
        let value = match path.to_str()? {
            "/sys/fs/cgroup/job/memory.max" => "1024\n",
            "/sys/fs/cgroup/job/memory.current" => "960\n",
            "/sys/fs/cgroup/job/child/memory.max" => "max\n",
            "/sys/fs/cgroup/job/full/memory.max" => "256",
            "/sys/fs/cgroup/job/full/memory.current" => "257",
            _ => return None,
        };
        Some(value.to_owned())
    };
    assert_eq!(cgroup_headroom("0::/job/child\n", read), Some(64));
    assert_eq!(cgroup_headroom("0::/job/full\n", read), Some(0));
    assert_eq!(cgroup_headroom("0::/other\n", read), None);
    assert_eq!(cgroup_headroom("0::/../job\n", read), None);
}

#[test]
fn h17_affine_surface_tail_and_channel_stride() -> Result<()> {
    for rows in [1, 31, 32, 33, 511, 512] {
        let channels = 64;
        let src: Vec<_> = (0..rows * channels).map(|i| (i % 32749) as u16).collect();
        let mut buf = vec![0; surface_alloc_bytes(channels, rows)];
        pack_fp16_surface(&src, rows, channels, &mut buf)?;
        let mut dst = vec![0u16; src.len()];
        unpack_fp16_surface(&buf, rows, channels, &mut dst)?;
        assert_eq!(dst, src);
        for c in 0..channels {
            let off = c * surface_row_stride(rows) + 2 * (rows - 1);
            assert_eq!(
                &buf[off..off + 2],
                &src[(rows - 1) * channels + c].to_le_bytes()
            );
        }
    }
    Ok(())
}

#[test]
fn fused_directory_views_keep_qkv_z_order_and_exclude_gdn_controls() -> Result<()> {
    use crate::metal::MetalContext;
    use crate::tensor::Tensor;
    use crate::weights::QuantWeights;

    let ctx = MetalContext::new()?;
    let linear = |rows, cols| -> Result<LinearWeights> {
        let codes: Vec<_> = (0..rows).flat_map(|i| vec![i as u8; cols]).collect();
        let shape = [rows, cols / 64];
        Ok(LinearWeights::Affine(QuantWeights {
            codes: Tensor::from_bytes(&ctx, &codes, &[rows, cols / 4], DType::U32)?,
            scales: Tensor::from_f32_as_bf16(
                &ctx,
                &vec![0.125; rows * cols / 64],
                &shape,
            )?,
            biases: Tensor::zeros(&ctx, &shape, DType::BF16)?,
            group_size: 64,
            bits: 8,
        }))
    };
    let stack = linear(192, 64)?;
    let output = linear(64, 64)?;
    let gate_up_proj = linear(128, 64)?;
    let shared = MlpWeights {
        gate_proj: gate_up_proj.view_rows(0, 64)?,
        up_proj: gate_up_proj.view_rows(64, 64)?,
        gate_up_proj,
        down_proj: linear(64, 64)?,
    };
    let layer = AffineLayer::new(&stack, 128, &output, &shared, 64, 64, 64)?;
    let rows = layer.input.pack()?;
    assert_eq!(rows.len(), 128 * 64);
    for (i, row) in rows.chunks_exact(64).enumerate() {
        assert!(row.iter().all(|&x| x == f16::from_f32(i as f32 * 0.125).to_bits()));
    }
    assert_eq!(layer.gate.pack()?, rows[..64 * 64]);
    assert_eq!(layer.up.pack()?, rows[64 * 64..]);
    let compiled = layer.compile(0, crate::ane::DRM_ANE_CHIP_H17, Some(32), Some(32));
    assert!(
        compiled.mixer_in.is_some()
            && compiled.mixer_out.is_some()
            && compiled.shared_ffn.is_some()
    );
    let shared_only = layer.compile(1, crate::ane::DRM_ANE_CHIP_H17, None, Some(32));
    assert!(
        shared_only.mixer_in.is_none()
            && shared_only.mixer_out.is_none()
            && shared_only.shared_ffn.is_some()
    );
    Ok(())
}
