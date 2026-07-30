"""Tests for the Flash-VAED implementation.

Everything runs on a deliberately tiny randomly-initialised Wan VAE so the whole
pipeline (surgery -> calibration -> pruning -> three-phase training) is exercised
in seconds on CPU without downloading weights.
"""

from __future__ import annotations

import copy

import pytest
import torch

import flash_vaed as fv
from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d
from flash_vaed.config import default_phases
from flash_vaed.ops import DepthwiseSeparableCausalConv3d, SpatialCausalConv3d

LATENT = (1, 4, 3, 8, 8)


def tiny_vae() -> AutoencoderKLWan:
    torch.manual_seed(0)
    return AutoencoderKLWan(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    ).eval()


def tiny_config(ratio: float = 1 / 4) -> fv.FlashVAEDConfig:
    config = fv.wan21_config()
    for stage in config.stages:
        if stage.prune_ratio:
            stage.prune_ratio = ratio
    return config


def latents(count: int = 3, seed: int = 0) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(LATENT, generator=generator) for _ in range(count)]


# --- configuration ---------------------------------------------------------


def test_stage_config_rejects_unknown_operator():
    with pytest.raises(ValueError, match="unknown operator"):
        fv.StageConfig("mid", "typo")


def test_config_rejects_duplicate_stages():
    with pytest.raises(ValueError, match="duplicate stage"):
        fv.FlashVAEDConfig([fv.StageConfig("mid"), fv.StageConfig("mid")])


def test_default_phases_preserves_explicit_empty_stage_lists():
    phases = default_phases(deep_stages=[], shallow_stages=[], steps=(0, 0, 0))
    assert all(phase.distill_stages == [] for phase in phases)


def test_default_phases_validates_step_schedule():
    with pytest.raises(ValueError, match="exactly three"):
        default_phases(steps=(1, 2))
    with pytest.raises(ValueError, match="non-negative"):
        default_phases(steps=(1, -1, 2))


# --- operators --------------------------------------------------------------


def test_spatial_conv_matches_dense_conv_on_static_clip():
    """``temporal_sum`` init is exact for input that does not change over time."""
    torch.manual_seed(0)
    dense = WanCausalConv3d(6, 5, 3, padding=1)
    spatial = SpatialCausalConv3d.from_conv(dense)
    frame = torch.randn(1, 6, 1, 9, 9)
    clip = frame.repeat(1, 1, 6, 1, 1)
    with torch.no_grad():
        reference = dense(clip)
        candidate = spatial(clip)
    # frames >= 2 no longer see the causal zero padding
    torch.testing.assert_close(candidate[:, :, 2:], reference[:, :, 2:], atol=1e-5, rtol=1e-4)


def test_dwsep_init_is_best_separable_approximation():
    """SVD init beats the mean-kernel init and is far better than random."""
    torch.manual_seed(0)
    dense = WanCausalConv3d(8, 8, 3, padding=1)
    clip = torch.randn(1, 8, 5, 8, 8)
    with torch.no_grad():
        reference = dense(clip)
        errors = {}
        for init in ("svd", "mean", "random"):
            module = DepthwiseSeparableCausalConv3d.from_conv(dense, init=init)
            errors[init] = float((module(clip) - reference).pow(2).mean())
    assert errors["svd"] < errors["mean"] < errors["random"]


def test_dwsep_parameter_reduction():
    dense = WanCausalConv3d(64, 64, 3, padding=1)
    separable = DepthwiseSeparableCausalConv3d.from_conv(dense)
    dense_params = sum(p.numel() for p in dense.parameters())
    sep_params = sum(p.numel() for p in separable.parameters())
    # 1/C_out + 1/N^3 = 1/64 + 1/27 (Eq. 10)
    assert sep_params / dense_params == pytest.approx(1 / 64 + 1 / 27, rel=0.05)


def test_causal_conv_matches_diffusers_reference():
    torch.manual_seed(0)
    reference = WanCausalConv3d(4, 6, 3, padding=1)
    ours = fv.CausalConv3d(4, 6, 3, padding=1)
    ours.load_state_dict(reference.state_dict())
    clip = torch.randn(1, 4, 4, 6, 6)
    with torch.no_grad():
        torch.testing.assert_close(ours(clip), reference(clip))


# --- linear algebra ---------------------------------------------------------


def test_greedy_selection_finds_the_independent_channels():
    torch.manual_seed(0)
    basis = torch.randn(512, 3)
    mixing = torch.randn(3, 5)
    feats = torch.cat([basis, basis @ mixing], dim=1)  # 8 channels, rank 3
    idx, curve = fv.greedy_channel_selection(feats, 3, return_curve=True)
    weight, bias = fv.least_squares(feats[:, idx], feats)
    assert float(fv.r2_score(feats, feats[:, idx] @ weight.t() + bias)) > 0.999
    assert curve[-1] > 0.999


def test_greedy_selection_beats_random_selection():
    torch.manual_seed(0)
    basis = torch.randn(1024, 4)
    feats = torch.cat([basis @ torch.randn(4, 12), 0.05 * torch.randn(1024, 4)], dim=1)
    idx, _ = fv.greedy_channel_selection(feats, 4)
    random_idx = torch.tensor([0, 12, 13, 14])

    def score(indices):
        weight, bias = fv.least_squares(feats[:, indices], feats)
        return float(fv.r2_score(feats, feats[:, indices] @ weight.t() + bias))

    assert score(idx) > score(random_idx)


def test_expressivity_loss_is_one_minus_r2():
    torch.manual_seed(0)
    feats = torch.randn(256, 6)
    idx = torch.tensor([0, 2, 4])
    weight, bias = fv.least_squares(feats[:, idx], feats)
    r2 = fv.r2_score(feats, feats[:, idx] @ weight.t() + bias)
    assert float(fv.expressivity_loss(feats, idx)) == pytest.approx(float(1 - r2), abs=1e-4)


def test_expressivity_loss_is_differentiable():
    feats = torch.randn(128, 6, requires_grad=True)
    fv.expressivity_loss(feats, torch.tensor([1, 3])).backward()
    assert feats.grad is not None and torch.isfinite(feats.grad).all()


# --- surgery ----------------------------------------------------------------


def test_cache_slot_count_covers_every_forward_increment():
    vae = tiny_vae()
    slots = fv.count_cache_slots(vae.decoder)
    # diffusers counts WanCausalConv3d instances, which additionally includes
    # kernel-1 shortcut convs; our structural count must not exceed it
    assert slots <= vae._cached_conv_counts["decoder"]
    with torch.no_grad():
        assert fv.decode_latents(vae, latents(1)[0]).shape == (1, 3, 9, 64, 64)


def test_operator_replacement_keeps_shapes_and_shrinks_params():
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    assert student.replaced == {
        "mid": 4,
        "up0": 4,
        "up1": 4,
        "up2": 4,
        "up3": 4,
        "rmsnorm_silu": 20,
    }
    with torch.no_grad():
        reference = fv.decode_latents(vae, latents(1)[0], clamp=True)
        candidate = student.decode(latents(1)[0])
    assert candidate.shape == reference.shape
    assert student.num_parameters() < sum(p.numel() for p in vae.decoder.parameters())


def test_operator_replacement_preserves_dtype():
    vae = tiny_vae().to(dtype=torch.bfloat16)
    student = fv.build_flash_vaed(vae, tiny_config())
    assert {parameter.dtype for parameter in student.decoder.parameters()} == {torch.bfloat16}


def test_fused_rmsnorm_silu_matches_unfused_path():
    vae = tiny_vae()
    config = tiny_config()
    config.fuse_rmsnorm_silu = False
    unfused = fv.build_flash_vaed(vae, config)
    config.fuse_rmsnorm_silu = True
    fused = fv.build_flash_vaed(vae, config)
    with torch.no_grad():
        torch.testing.assert_close(fused.decode(latents(1)[0]), unfused.decode(latents(1)[0]))
    assert fused.replaced["rmsnorm_silu"] > 0


def test_time_conv_is_preserved_by_default():
    """Replacing the temporal upsampler would silently drop temporal upsampling."""
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    for stage in ("up0", "up1"):
        block = fv.stage_modules(student.decoder)[stage]
        assert isinstance(block.upsamplers[0].time_conv, WanCausalConv3d)


def test_diffusers_decode_path_works_after_surgery():
    """``patch_cache_counts`` keeps ``AutoencoderKLWan.decode`` usable."""
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    with torch.no_grad():
        out = student.vae.decode(latents(1)[0]).sample
    assert out.shape == (1, 3, 9, 64, 64)
    assert torch.isfinite(out).all()


# --- pruning ----------------------------------------------------------------


def test_prune_chain_covers_the_pruned_suffix():
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    names = student.chain.names
    assert names[0] == "entry:up2"
    assert "up2.upsamplers.0.out" in names
    assert names[-1] == "up3.resnets.1.out"
    # two points per residual block (post-conv1 and block output)
    assert sum(n.startswith("up2.resnets") for n in names) == 4
    assert len(student.chain.shortcuts) == 4


def test_non_suffix_prune_config_is_rejected():
    vae = tiny_vae()
    config = tiny_config()
    config.stage("up3").prune_ratio = None
    with pytest.raises(NotImplementedError):
        fv.build_flash_vaed(vae, config)


def test_pruning_slices_every_stage_consistently():
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    solution, _ = fv.calibrate(student.vae, student.decoder, student.chain, latents(), 256, device="cpu")
    unpruned_params = student.num_parameters()
    pruned = fv.prune_flash_vaed(student, solution)

    assert pruned.num_parameters() < unpruned_params
    with torch.no_grad():
        out = pruned.decode(latents(1)[0])
    assert out.shape == (1, 3, 9, 64, 64)
    assert torch.isfinite(out).all()

    up2 = fv.stage_modules(pruned.decoder)["up2"]
    kept = len(solution.indices["up2.resnets.0.out"])
    assert up2.resnets[0].conv2.out_channels == kept
    assert up2.resnets[0].conv_shortcut.out_channels == kept
    assert up2.resnets[0].norm2.gamma.shape[0] == len(solution.indices["up2.resnets.0.mid"])
    head_kept = len(solution.indices["up3.resnets.1.out"])
    assert pruned.decoder.conv_out.in_channels == head_kept
    assert pruned.decoder.norm_out.gamma.shape[0] == head_kept


def test_injected_shortcut_uses_the_least_squares_matrix():
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    solution, features = fv.calibrate(student.vae, student.decoder, student.chain, latents(), 256, device="cpu")
    pruned = fv.prune_flash_vaed(student, solution)

    job = pruned.chain.shortcuts[0]
    weight = job.block.conv_shortcut.weight.detach().reshape(job.block.out_dim, job.block.in_dim)
    torch.testing.assert_close(weight, solution.shortcuts[job.out_point][0], atol=1e-6, rtol=1e-5)

    # W really maps the retained input channels onto the retained output channels
    feats = features[job.in_point]
    source = feats[:, solution.indices[job.in_point]]
    target = feats[:, solution.indices[job.out_point]]
    predicted = source @ weight.t() + solution.shortcuts[job.out_point][1]
    assert float(fv.r2_score(target, predicted)) > 0.5


def test_reported_r2_matches_a_recomputed_reconstruction():
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    solution, features = fv.calibrate(student.vae, student.decoder, student.chain, latents(), 256, device="cpu")
    for name, (weight, bias) in solution.reconstruction.items():
        feats = features[name]
        recomputed = fv.r2_score(feats, feats[:, solution.indices[name]] @ weight.t() + bias)
        assert float(recomputed) == pytest.approx(solution.r2[name], abs=1e-4)


def test_pruning_is_reproducible_from_saved_indices():
    vae = tiny_vae()
    config = tiny_config()
    student = fv.build_flash_vaed(vae, config)
    solution, _ = fv.calibrate(student.vae, student.decoder, student.chain, latents(), 256, device="cpu")
    pruned = fv.prune_flash_vaed(student, solution)
    rebuilt = fv.build_flash_vaed(vae, config, solution=solution)
    rebuilt.decoder.load_state_dict(pruned.decoder.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(pruned.decode(latents(1)[0]), rebuilt.decode(latents(1)[0]))


def test_save_load_roundtrip(tmp_path):
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    solution, _ = fv.calibrate(student.vae, student.decoder, student.chain, latents(), 256, device="cpu")
    pruned = fv.prune_flash_vaed(student, solution)
    path = tmp_path / "flash.pt"
    fv.save_flash_vaed(pruned, path)
    reloaded = fv.load_flash_vaed(vae, path)
    with torch.no_grad():
        torch.testing.assert_close(pruned.decode(latents(1)[0]), reloaded.decode(latents(1)[0]))


def test_native_diffusers_model_decode_contract_and_roundtrip(tmp_path):
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    solution, _ = fv.calibrate(
        student.vae,
        student.decoder,
        student.chain,
        latents(),
        256,
        device="cpu",
    )
    pruned = fv.prune_flash_vaed(student, solution)
    native = fv.as_diffusers_model(pruned)

    z = latents(1)[0]
    with torch.no_grad():
        expected = pruned.decode(z)
        output = native.decode(z)
        torch.testing.assert_close(output.sample, expected)
        torch.testing.assert_close(native.decode(z, return_dict=False)[0], expected)

    path = tmp_path / "diffusers_vae"
    native.save_pretrained(path)
    reloaded = fv.FlashAutoencoderKLWan.from_pretrained(path)
    assert reloaded.config._class_name == "FlashAutoencoderKLWan"
    with torch.no_grad():
        torch.testing.assert_close(reloaded.decode(z).sample, expected)


def test_gradient_mask_freezes_to_be_pruned_channels():
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    solution, _ = fv.calibrate(student.vae, student.decoder, student.chain, latents(), 256, device="cpu")
    point = student.chain.by_name("up2.resnets.0.out")
    conv = point.producers[0][0]

    with fv.GradientMask(student.chain, solution.indices) as mask:
        assert mask.masked_params > 0
        student.decode(latents(1)[0], clamp=False).pow(2).mean().backward()
        grad = conv.conv.weight.grad
        keep = solution.indices["up2.resnets.0.out"]
        frozen = torch.tensor([i for i in range(grad.shape[0]) if i not in set(keep.tolist())])
        assert torch.count_nonzero(grad[frozen]) == 0
        assert torch.count_nonzero(grad[keep]) > 0


# --- training ---------------------------------------------------------------


def test_three_phase_pipeline_runs_and_prunes(tmp_path):
    vae = tiny_vae()
    config = tiny_config()
    dataset = fv.SyntheticLatentDataset(length=4, channels=4, latent_frames=2, height=8, width=8)
    loader = fv.build_dataloader(dataset, batch_size=1, num_workers=0, shuffle=False)
    train_cfg = fv.TrainConfig(
        device="cpu",
        amp_dtype=None,
        log_every=100,
        ckpt_every=0,
        out_dir=str(tmp_path),
        calib_batches=2,
        calib_samples=128,
        target="teacher",
    )
    student, report = fv.run_pipeline(vae, config, loader, train_cfg, phases=default_phases(steps=(2, 2, 2)))

    assert [phase["index"] for phase in report["phases"]] == [1, 2, 3]
    assert report["params"]["flash_decoder_pruned"] < report["params"]["flash_decoder_unpruned"]
    assert report["params"]["flash_decoder_unpruned"] < report["params"]["teacher_decoder"]
    assert student.solution is not None
    for phase in report["phases"]:
        assert all(torch.isfinite(torch.tensor(entry["loss"])) for entry in phase["final"])
    # phase 2 is supposed to make the retained channels more expressive
    assert sum(report["r2_after_enhancement"].values()) > sum(report["r2_after_selection"].values())
    assert (tmp_path / "phase3_final.pt").exists()
    assert (tmp_path / "report.json").exists()


def test_training_defaults_to_bf16_weights(tmp_path):
    """Weights are cast to bf16; the fp32-sensitive loss terms still work."""
    train_cfg = fv.TrainConfig(device="cpu", out_dir=str(tmp_path), ckpt_every=0, log_every=100)
    assert train_cfg.dtype == "bf16" and train_cfg.amp_dtype is None

    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    dataset = fv.SyntheticLatentDataset(length=2, channels=4, latent_frames=2, height=8, width=8)
    loader = fv.build_dataloader(dataset, batch_size=1, num_workers=0, shuffle=False)
    phase = default_phases(steps=(1, 1, 1))[0]
    result = fv.run_phase(vae, student, loader, phase, train_cfg)

    assert next(student.decoder.parameters()).dtype is torch.bfloat16
    assert student.decode(latents(1)[0]).dtype is torch.bfloat16
    assert torch.isfinite(torch.tensor(result["history"][-1]["loss"]))


def test_dtype_and_amp_are_mutually_exclusive(tmp_path):
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    dataset = fv.SyntheticLatentDataset(length=1, channels=4, latent_frames=2, height=8, width=8)
    loader = fv.build_dataloader(dataset, batch_size=1, num_workers=0, shuffle=False, drop_last=False)
    train_cfg = fv.TrainConfig(device="cpu", dtype="bf16", amp_dtype="bf16", out_dir=str(tmp_path))
    with pytest.raises(ValueError, match="not both"):
        fv.run_phase(vae, student, loader, default_phases(steps=(1, 1, 1))[0], train_cfg)


def test_fp32_pipeline_still_runs(tmp_path):
    vae = tiny_vae()
    dataset = fv.SyntheticLatentDataset(length=2, channels=4, latent_frames=2, height=8, width=8)
    loader = fv.build_dataloader(dataset, batch_size=1, num_workers=0, shuffle=False)
    train_cfg = fv.TrainConfig(
        device="cpu", dtype="fp32", out_dir=str(tmp_path), ckpt_every=0, log_every=100, target="teacher"
    )
    student = fv.build_flash_vaed(vae, tiny_config())
    result = fv.run_phase(vae, student, loader, default_phases(steps=(1, 1, 1))[0], train_cfg)
    assert next(student.decoder.parameters()).dtype is torch.float32
    assert torch.isfinite(torch.tensor(result["history"][-1]["loss"]))


def test_decode_accepts_fp32_latents_on_a_bf16_decoder():
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    student.vae.to(dtype=torch.bfloat16)
    out = student.decode(latents(1)[0])  # fp32 latent, bf16 weights
    assert out.dtype is torch.bfloat16 and torch.isfinite(out).all()


def test_phase3_sigma_is_initialised_from_w():
    from flash_vaed.distill import build_sigmas

    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    teacher_decoder = copy.deepcopy(vae.decoder)
    solution, _ = fv.calibrate(student.vae, student.decoder, student.chain, latents(), 256, device="cpu")
    pruned = fv.prune_flash_vaed(student, solution)

    sigmas = build_sigmas(pruned, teacher_decoder, ["up2", "up3"], solution)
    weight, _ = solution.reconstruction[solution.stage_outputs["up3"]]
    torch.testing.assert_close(sigmas["up3"].proj.weight.detach().reshape(weight.shape), weight, atol=1e-6, rtol=1e-5)
    # identity for unpruned stages
    assert build_sigmas(pruned, teacher_decoder, ["mid"], solution)["mid"].identity


def test_distill_loss_needs_sigma_for_width_mismatch():
    student = {"up3": torch.randn(1, 2, 3, 4, 4)}
    teacher = {"up3": torch.randn(1, 8, 3, 4, 4)}
    with pytest.raises(ValueError):
        fv.losses.distill_loss(student, teacher)


# --- metrics / benchmarking -------------------------------------------------


def test_metrics_and_benchmark_run_on_cpu():
    vae = tiny_vae()
    student = fv.build_flash_vaed(vae, tiny_config())
    batches = [{"latent": z} for z in latents(2)]
    scores = fv.evaluate_decoder(vae, batches, decoder=student.decoder, reference=vae.decoder, device="cpu")
    assert set(scores) == {"psnr", "ssim", "lpips"}
    assert scores["psnr"] > 0

    result = fv.benchmark_decoder(
        student.vae, student.decoder, latent_shape=LATENT, warmup=1, iterations=1, device="cpu"
    )
    assert result.fps > 0 and result.frames == 9
    assert fv.profile_summary(student.decoder)["total"] == student.num_parameters()


def test_psnr_of_identical_videos_is_large():
    video = torch.rand(1, 3, 4, 8, 8) * 2 - 1
    assert float(fv.psnr(video, video)) > 100
