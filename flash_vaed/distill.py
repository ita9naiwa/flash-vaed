"""Three-phase dynamic distillation training (Sec. 3.3).

    phase 1  global structure   distil the deep stages, no pruning
    phase 2  channel enhancement  + L_ce on the to-be-pruned tensors, with the
                                   App. A.3 gradient mask
    phase 3  fine-grained recovery  prune, inject W-initialised shortcuts, and
                                    distil the shallow stages through sigma

:func:`run_pipeline` wires the phases together (including the calibration steps
that sit between them); :func:`run_phase` runs a single phase.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist
import torch.nn as nn

from .build import FlashVAED, build_flash_vaed, prune_flash_vaed, save_flash_vaed
from .calibrate import calibrate
from .config import FlashVAEDConfig, LossConfig, PhaseConfig, default_phases
from .losses import LPIPSLoss, ProjectionSigma, distill_loss, expressivity_term, ssim_loss
from .prune import GradientMask, PruneSolution
from .runtime import FeatureTaps, decode_latents, row_sampler
from .wan_topology import count_cache_slots, feature_taps

__all__ = ["TrainConfig", "run_phase", "run_pipeline"]


@dataclass
class TrainConfig:
    """Optimisation settings (paper defaults: AdamW, lr 1e-4, wd 1e-4)."""

    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float | None = 1.0
    # Weights and activations run in this dtype. The loss terms that need fp32
    # (SSIM, LPIPS, the L1/distill reductions, and every solve in linalg.py)
    # upcast internally, so bf16 weights change nothing numerically there.
    dtype: str = "bf16"
    # Optional autocast *instead of* casting the weights: slower and heavier, but
    # it keeps AdamW master weights in fp32, which matters if bf16 rounding
    # starts eating lr=1e-4 updates late in training.
    amp_dtype: str | None = None
    grad_accum: int = 1
    log_every: int = 20
    ckpt_every: int = 1000
    ce_samples: int = 4096
    lpips_frames: int = 8
    target: str = "dataset"  # "dataset" (paired video) or "teacher" (teacher output)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    out_dir: str = "runs/flash_vaed"
    calib_batches: int = 8
    calib_samples: int = 2048
    # Wan's native gradient-checkpointing flags are inert. Recompute one
    # streaming latent-frame chunk at a time to keep activation memory bounded.
    checkpoint_chunks: bool = True
    losses: LossConfig = field(default_factory=LossConfig)
    rank: int = 0
    world_size: int = 1


_DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    None: None,
    "none": None,
}


def _autocast_dtype(name: str | None) -> torch.dtype | None:
    dtype = _DTYPES[name]
    return None if dtype is torch.float32 else dtype


def _weight_dtype(name: str | None) -> torch.dtype:
    return _DTYPES[name] or torch.float32


def cycle(loader: Iterable) -> Iterator:
    while True:
        for batch in loader:
            yield batch


def _as_batch(batch) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Accept ``(latent, video)``, ``{"latent":..., "video":...}`` or a bare latent."""
    if isinstance(batch, dict):
        return batch["latent"], batch.get("video")
    if isinstance(batch, (tuple, list)):
        return batch[0], batch[1] if len(batch) > 1 else None
    return batch, None


def build_sigmas(
    student: FlashVAED,
    teacher_decoder: nn.Module,
    stages: list[str],
    solution: PruneSolution | None,
) -> nn.ModuleDict:
    """Adaptation layers of Eq. 4, one per distilled stage.

    Identity while widths agree; otherwise a ``1x1`` conv initialised with the
    reconstruction ``W`` of the stage-output tensor (Table 3 shows this beats
    random init by ~6%).
    """
    student_taps = feature_taps(student.decoder)
    teacher_taps = feature_taps(teacher_decoder)
    sigmas = nn.ModuleDict()
    for stage in stages:
        in_ch = _stage_width(student_taps[stage])
        out_ch = _stage_width(teacher_taps[stage])
        weight = bias = None
        if in_ch != out_ch:
            if solution is None:
                raise ValueError(f"stage {stage!r} was pruned but no PruneSolution was provided for sigma init")
            point = solution.stage_outputs.get(stage)
            if point is None or point not in solution.reconstruction:
                raise KeyError(f"no reconstruction matrix for the output of stage {stage!r}")
            weight, bias = solution.reconstruction[point]
            if tuple(weight.shape) != (out_ch, in_ch):
                raise ValueError(
                    f"sigma init for {stage!r} has shape {tuple(weight.shape)}, expected {(out_ch, in_ch)}"
                )
        sigmas[stage] = ProjectionSigma(in_ch, out_ch, weight, bias)
    return sigmas


def _stage_width(stage: nn.Module) -> int:
    """Output channel count of a decoder stage."""
    upsamplers = getattr(stage, "upsamplers", None)
    if upsamplers is not None:
        return upsamplers[0].resample[1].out_channels
    return stage.resnets[-1].out_dim


def run_phase(
    teacher: nn.Module,
    student: FlashVAED,
    loader: Iterable,
    phase: PhaseConfig,
    train_cfg: TrainConfig,
    solution: PruneSolution | None = None,
    lpips: LPIPSLoss | None = None,
    checkpoint_callback: Callable[[int, FlashVAED], None] | None = None,
) -> dict:
    """Train one phase; returns a history dict of loss terms."""
    device = torch.device(train_cfg.device)
    weights = train_cfg.losses
    out_dir = Path(train_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = _weight_dtype(train_cfg.dtype)
    amp_dtype = _autocast_dtype(train_cfg.amp_dtype)
    if amp_dtype is not None and dtype is not torch.float32:
        raise ValueError("use either dtype (cast the weights) or amp_dtype (autocast fp32 weights), not both")

    teacher.eval().to(device=device, dtype=dtype)
    for param in teacher.parameters():
        param.requires_grad_(False)
    student.vae.to(device=device, dtype=dtype)
    student.decoder.train()

    teacher_slots = count_cache_slots(teacher.decoder)
    student_taps = {s: feature_taps(student.decoder)[s] for s in phase.distill_stages}
    teacher_taps = {s: feature_taps(teacher.decoder)[s] for s in phase.distill_stages}
    sigmas = build_sigmas(student, teacher.decoder, phase.distill_stages, solution).to(device=device, dtype=dtype)

    point_taps: dict[str, nn.Module] = {}
    retained: dict[str, torch.Tensor] = {}
    if phase.use_expressivity:
        if solution is None:
            raise ValueError("phase 2 needs a PruneSolution to know which channels are retained")
        point_taps = {p.name: p.tap for p in student.chain.points}
        retained = solution.indices

    params = list(student.decoder.parameters()) + list(sigmas.parameters())
    optimizer = torch.optim.AdamW([p for p in params if p.requires_grad], lr=phase.lr, weight_decay=phase.weight_decay)
    mask = GradientMask(student.chain, solution.indices) if phase.use_gradient_mask and solution else None
    if lpips is None:
        lpips = LPIPSLoss(weights.lpips_net, max_frames=train_cfg.lpips_frames).to(device)

    history: list[dict] = []
    log_path = out_dir / f"phase{phase.index}_log.jsonl"
    batches = cycle(loader)
    started = time.time()

    for step in range(1, phase.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        totals: dict[str, float] = {}

        for _ in range(train_cfg.grad_accum):
            latent, video = _as_batch(next(batches))
            latent = latent.to(device=device, dtype=dtype)
            video = video.to(device=device, dtype=dtype) if video is not None else None

            with torch.no_grad(), FeatureTaps(teacher_taps, detach=True) as tap_t:
                with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None and device.type == "cuda"):
                    teacher_video = decode_latents(teacher, latent, clamp=False, cache_slots=teacher_slots)
                teacher_feats = tap_t.features()

            target = video if (video is not None and train_cfg.target == "dataset") else teacher_video
            target = target.detach()

            tap_s = FeatureTaps(student_taps)
            tap_points = (
                FeatureTaps(
                    point_taps,
                    sampler=row_sampler(max(1, train_cfg.ce_samples // latent.shape[2])),
                )
                if point_taps
                else None
            )
            active_taps = [tap_s] + ([tap_points] if tap_points is not None else [])
            with torch.autocast(
                "cuda",
                dtype=amp_dtype,
                enabled=amp_dtype is not None and device.type == "cuda",
            ):
                student_video = decode_latents(
                    student.vae,
                    latent,
                    student.decoder,
                    clamp=False,
                    cache_slots=student.cache_slots,
                    taps=active_taps,
                    checkpoint_chunks=train_cfg.checkpoint_chunks,
                )
            student_feats = tap_s.features()
            terms = {
                "l1": (student_video.float() - target.float()).abs().mean(),
                "ssim": ssim_loss(student_video, target),
                "distill": distill_loss(student_feats, teacher_feats, sigmas),
                "lpips": lpips(student_video, target),
            }
            loss = (
                weights.l1 * terms["l1"]
                + weights.ssim * terms["ssim"]
                + weights.distill * terms["distill"]
                + weights.lpips * terms["lpips"]
            )
            if phase.use_expressivity:
                point_feats = tap_points.features()
                terms["ce"] = expressivity_term(point_feats, retained, max_samples=train_cfg.ce_samples)
                loss = loss + weights.expressivity * terms["ce"]

            (loss / train_cfg.grad_accum).backward()
            totals["loss"] = totals.get("loss", 0.0) + float(loss.detach()) / train_cfg.grad_accum
            for key, value in terms.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach()) / train_cfg.grad_accum

        if train_cfg.world_size > 1:
            for param in params:
                if param.requires_grad and param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                    param.grad.div_(train_cfg.world_size)
        if train_cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_([p for p in params if p.requires_grad], train_cfg.grad_clip)
        optimizer.step()

        totals["step"] = step
        totals["phase"] = phase.index
        history.append(totals)
        if train_cfg.rank == 0 and (step % train_cfg.log_every == 0 or step == 1):
            elapsed = time.time() - started
            message = " ".join(f"{k}={v:.4f}" for k, v in totals.items() if k not in ("step", "phase"))
            print(f"[phase {phase.index}] step {step}/{phase.steps} {message} ({elapsed:.1f}s)", flush=True)
            with log_path.open("a") as handle:
                handle.write(json.dumps(totals) + "\n")
        if train_cfg.rank == 0 and train_cfg.ckpt_every and step % train_cfg.ckpt_every == 0:
            save_flash_vaed(student, out_dir / f"phase{phase.index}_step{step}.pt")
            if checkpoint_callback is not None:
                checkpoint_callback(step, student)

    if mask is not None:
        mask.remove()
    if train_cfg.rank == 0:
        save_flash_vaed(student, out_dir / f"phase{phase.index}_final.pt")
    if train_cfg.world_size > 1:
        dist.barrier()
    return {"phase": phase.index, "history": history}


def run_pipeline(
    teacher: nn.Module,
    config: FlashVAEDConfig,
    loader: Iterable,
    train_cfg: TrainConfig,
    phases: list[PhaseConfig] | None = None,
    calib_latents: Iterable[torch.Tensor] | None = None,
    checkpoint_callback: Callable[[int, int, FlashVAED], None] | None = None,
) -> tuple[FlashVAED, dict]:
    """Run phase 1 -> calibration -> phase 2 -> refit -> pruning -> phase 3.

    Args:
        teacher: the original ``AutoencoderKLWan``.
        config: Flash-VAED architecture configuration.
        loader: yields ``(latent, video)`` pairs (video optional).
        train_cfg: optimisation settings.
        phases: schedule; :func:`flash_vaed.config.default_phases` by default.
        calib_latents: latents used for calibration; the first
            ``train_cfg.calib_batches`` batches of ``loader`` when omitted.

    Returns the phase-3 (pruned) student and a report.
    """
    torch.manual_seed(train_cfg.seed)
    device = torch.device(train_cfg.device)
    out_dir = Path(train_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phases = phases or default_phases(shallow_stages=config.pruned_stages or None)
    train_cfg.losses = config.losses

    dtype = _weight_dtype(train_cfg.dtype)
    teacher = teacher.to(device=device, dtype=dtype).eval()
    student = build_flash_vaed(teacher, config)
    student.vae.to(device=device, dtype=dtype)
    # LPIPS stays in fp32: it is a frozen scoring network, not part of the student.
    lpips = LPIPSLoss(config.losses.lpips_net, max_frames=train_cfg.lpips_frames).to(device)
    report: dict = {"phases": [], "params": {}}
    report["params"]["teacher_decoder"] = sum(p.numel() for p in teacher.decoder.parameters())
    report["params"]["flash_decoder_unpruned"] = student.num_parameters()

    def calib_batches() -> list[torch.Tensor]:
        source = calib_latents if calib_latents is not None else loader
        out = []
        for batch in source:
            latent, _ = _as_batch(batch)
            out.append(latent.to(device=device, dtype=dtype))
            if len(out) >= train_cfg.calib_batches:
                break
        return out

    solution: PruneSolution | None = None

    def distributed_calibrate(indices: dict[str, torch.Tensor] | None = None) -> PruneSolution:
        if train_cfg.rank == 0:
            fitted, _ = calibrate(
                student.vae,
                student.decoder,
                student.chain,
                calib_batches(),
                train_cfg.calib_samples,
                indices=indices,
                device=device,
            )
            payload = [fitted]
        else:
            payload = [None]
        if train_cfg.world_size > 1:
            dist.broadcast_object_list(payload, src=0, device=device)
        return payload[0]

    for phase in phases:
        if phase.index == 2 and solution is None:
            # selection has to precede phase 2: L_ce and the gradient mask both
            # need to know which channels will be retained.
            solution = distributed_calibrate()
            if train_cfg.rank == 0:
                solution.save(out_dir / "prune_selection.pt")
                print(solution.summary(), flush=True)
            report["r2_after_selection"] = dict(solution.r2)

        if phase.pruned and not student.solution:
            if solution is None:
                solution = distributed_calibrate()
            # refit W on the phase-2 features, keeping the retained channels
            solution = distributed_calibrate(indices=solution.indices)
            if train_cfg.rank == 0:
                solution.save(out_dir / "prune_solution.pt")
            report["r2_after_enhancement"] = dict(solution.r2)
            if train_cfg.rank == 0:
                print(solution.summary(), flush=True)
            student = prune_flash_vaed(student, solution)
            student.vae.to(device)
            report["params"]["flash_decoder_pruned"] = student.num_parameters()

        phase_callback = (
            (lambda step, model, phase_index=phase.index: checkpoint_callback(phase_index, step, model))
            if checkpoint_callback is not None
            else None
        )
        result = run_phase(
            teacher,
            student,
            loader,
            phase,
            train_cfg,
            solution=solution,
            lpips=lpips,
            checkpoint_callback=phase_callback,
        )
        report["phases"].append({"index": phase.index, "steps": phase.steps, "final": result["history"][-1:]})

    if train_cfg.rank == 0:
        with (out_dir / "report.json").open("w") as handle:
            json.dump(
                {"report": report, "train_cfg": _serialisable(train_cfg), "config": config.to_dict()},
                handle,
                indent=2,
            )
    return student, report


def _serialisable(cfg: TrainConfig) -> dict:
    data = asdict(cfg)
    return data
