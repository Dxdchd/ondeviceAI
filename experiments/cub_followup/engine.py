"""고정한 학습 조건으로 epoch 단위 학습과 재개를 수행한다."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .protocol import learning_factor
from .runtime import native
from .storage import EpochStore, atomic_json, save_tensor_file, writer


@dataclass(frozen=True)
class TrainSpec:
    mode: str
    epochs: int
    seed: int
    batch_size: int
    effective_batch_size: int
    lr: float
    head_lr: float
    weight_decay: float
    stream_offset: int = 0
    num_workers: int = 2
    amp: bool = True
    eval_batch_size: int = 16


def specification(mode, *, stream_offset=0, seed=42):
    if mode in ("kd", "baseline"):
        return TrainSpec(mode, 60, seed, 16, 64, .0003, .0003, .0001)
    if mode == "recovery":
        return TrainSpec(mode, 5, 20261013, 16, 64, 1e-5, 1e-4, .05,
                         stream_offset=stream_offset, eval_batch_size=8)
    if mode == "tiny":
        return TrainSpec(mode, 20, 0, 8, 8, 1e-5, 1e-4, .01, num_workers=0, eval_batch_size=8)
    raise ValueError("알 수 없는 학습 방식입니다.")


def loss_components(output, labels, target, mode):
    n = native()
    if mode == "kd":
        return n["train"].kd_loss(output.float(), labels, target, 4.0, .5)
    ce = F.cross_entropy(output.float(), labels)
    if mode in ("tiny", "baseline"):
        return ce, ce.detach(), ce.detach().new_zeros(())
    kl = F.kl_div(F.log_softmax(output.float() / 4, dim=1),
                  F.softmax(target.detach().float() / 4, dim=1), reduction="batchmean") * 16
    return ce + .5 * kl, ce.detach(), kl.detach()


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return deepcopy(value)


def _optimizer(model, spec):
    if spec.mode in ("kd", "baseline"):
        groups = [{"params": list(model.parameters()), "lr": spec.lr, "base_lr": spec.lr, "name": "all"}]
    else:
        head = list(model.head.parameters())
        head_ids = {id(p) for p in head}
        groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids],
                   "lr": spec.lr, "base_lr": spec.lr, "name": "backbone"},
                  {"params": head, "lr": spec.head_lr, "base_lr": spec.head_lr, "name": "head"}]
    return torch.optim.AdamW(groups, weight_decay=spec.weight_decay)


def fit(model, train_set, val_set, directory, spec, contract, model_spec, *,
        teacher=None, layout=None, device="cuda", stop_after_epoch=None, fixture=False):
    """완료 epoch의 optimizer, scaler, RNG, BEST와 LAST를 함께 저장한다."""
    n = native()
    io = n["io"]
    if spec.mode not in ("kd", "baseline", "tiny", "recovery"):
        raise ValueError("학습 방식이 다릅니다.")
    if not fixture and (device != "cuda" or not spec.amp):
        raise ValueError("본실험은 Colab CUDA와 AMP를 사용합니다.")
    if not fixture and spec != specification(spec.mode, stream_offset=spec.stream_offset, seed=spec.seed):
        raise ValueError("고정한 학습 조건을 변경할 수 없습니다.")
    if spec.batch_size < 1 or spec.effective_batch_size % spec.batch_size:
        raise ValueError("유효 배치는 실제 배치의 정수배여야 합니다.")
    if spec.mode in ("kd", "recovery") and teacher is None:
        raise ValueError("KD와 회복 학습에는 Teacher가 필요합니다.")
    directory = Path(directory)
    full_contract = {**contract, "train_spec": asdict(spec), "model_spec": model_spec,
                     "layout": layout, "fixture": fixture, "device": device}
    with writer(directory):
        store = EpochStore(directory, full_contract)
        io.seed_everything(spec.seed)
        model.to(device).requires_grad_(True)
        if teacher is not None:
            teacher.to(device).eval().requires_grad_(False)
            teacher_digest = io.model_state_identity(teacher.state_dict())
        optimizer = _optimizer(model, spec)
        amp = spec.amp and device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        generator = torch.Generator().manual_seed(spec.seed)
        saved = store.load()
        history, best, start = [], None, 0
        if saved is not None:
            if io.model_state_identity(saved["model_state"]) != saved["model_digest"]:
                raise ValueError("재개 모델 digest가 다릅니다.")
            if io.model_state_identity(saved["best"]["model_state"]) != saved["best"]["model_digest"]:
                raise ValueError("재개 BEST digest가 다릅니다.")
            model.load_state_dict(saved["model_state"], strict=True)
            optimizer.load_state_dict(saved["optimizer_state"])
            scaler.load_state_dict(saved["scaler_state"])
            generator.set_state(saved["generator_state"])
            io.restore_rng(saved["rng_state"])
            history, best, start = saved["history"], saved["best"], saved["next_epoch"]
        if stop_after_epoch is not None and not 1 <= stop_after_epoch <= spec.epochs:
            raise ValueError("중단 epoch 범위가 잘못되었습니다.")
        accumulation = spec.effective_batch_size // spec.batch_size
        if spec.mode == "tiny":
            train_set.epoch = train_set.seed = None
        for epoch in range(start, spec.epochs):
            if stop_after_epoch is not None and epoch >= stop_after_epoch:
                break
            if spec.mode != "tiny":
                stream_epoch = epoch + spec.stream_offset
                epoch_seed = spec.seed + stream_epoch * 100003
                io.seed_everything(epoch_seed)
                train_set.set_epoch(stream_epoch, spec.seed)
                generator.manual_seed(epoch_seed)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * learning_factor(spec.mode, epoch, spec.epochs)
            loader = DataLoader(train_set, batch_size=spec.batch_size, shuffle=True,
                                generator=generator, num_workers=spec.num_workers,
                                pin_memory=device.startswith("cuda"), drop_last=False)
            if len(loader) == 0:
                raise ValueError("빈 학습 데이터입니다.")
            model.train()
            optimizer.zero_grad(set_to_none=True)
            samples = correct = group_samples = applied = skipped = consecutive_skips = 0
            total_loss = total_ce = total_kl = 0.0
            if device.startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            for index, (images, labels, _) in enumerate(loader):
                images, labels = images.to(device), labels.to(device)
                target = None
                if teacher is not None:
                    with torch.no_grad(), torch.autocast(device_type=device.split(":")[0],
                                                        enabled=amp and spec.mode == "kd"):
                        target = teacher(images.float()).float()
                    if not bool(torch.isfinite(target).all()):
                        raise FloatingPointError("Teacher 출력에 NaN 또는 Inf가 있습니다.")
                with torch.autocast(device_type=device.split(":")[0], enabled=amp):
                    output = model(images)
                    if spec.mode == "tiny":
                        loss = F.cross_entropy(output, labels)
                        ce, kl = loss.detach(), loss.detach().new_zeros(())
                    elif spec.mode in ("kd", "baseline"):
                        loss, ce, kl = loss_components(output, labels, target, spec.mode)
                if spec.mode == "recovery":
                    with torch.autocast(device_type=device.split(":")[0], enabled=False):
                        loss, ce, kl = loss_components(output, labels, target, spec.mode)
                if not bool(torch.isfinite(output).all()) or not bool(torch.isfinite(loss)):
                    raise FloatingPointError("학습 출력 또는 loss에 NaN 또는 Inf가 있습니다.")
                count = len(labels)
                if spec.mode == "tiny":
                    scaler.scale(loss).backward()
                else:
                    scaler.scale(loss * count).backward()
                group_samples += count
                if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                    scaler.unscale_(optimizer)
                    if spec.mode != "tiny":
                        for parameter in model.parameters():
                            if parameter.grad is not None:
                                parameter.grad.div_(group_samples)
                    finite = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
                    if not finite and not amp:
                        raise FloatingPointError("FP32 gradient가 유한하지 않습니다.")
                    scaler.step(optimizer)
                    scaler.update()
                    applied += int(finite)
                    skipped += int(not finite)
                    consecutive_skips = 0 if finite else consecutive_skips + 1
                    if consecutive_skips > 16:
                        raise FloatingPointError("AMP update가 연속 16회를 초과해 건너뛰어졌습니다.")
                    optimizer.zero_grad(set_to_none=True)
                    group_samples = 0
                samples += count
                correct += int((output.argmax(1) == labels).sum())
                total_loss += float(loss.detach()) * count
                total_ce += float(ce) * count
                total_kl += float(kl) * count
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            train_seconds = time.perf_counter() - started
            val_started = time.perf_counter()
            logits, labels, _ = n["train"].predict(model, val_set, spec.eval_batch_size,
                                                  spec.num_workers, device)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("검증 출력에 NaN 또는 Inf가 있습니다.")
            metrics = n["metrics"].classification_metrics(logits, labels, logits.shape[1])
            row = {"epoch": epoch + 1, "stream_epoch": epoch + spec.stream_offset,
                   "train_samples": samples, "train_loss": total_loss / samples,
                   "train_ce": total_ce / samples, "train_kl_t2": total_kl / samples,
                   "train_accuracy_pct": 100 * correct / samples,
                   "val_accuracy_pct": metrics["accuracy_pct"], "val_loss": metrics["loss"],
                   "train_seconds": train_seconds, "validation_seconds": time.perf_counter() - val_started,
                   "applied_steps": applied, "amp_skips": skipped,
                   "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else None,
                   "learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups}}
            history.append(row)
            state = _cpu(model.state_dict())
            digest = io.model_state_identity(state)
            if best is None or (-row["val_accuracy_pct"], row["val_loss"]) < (
                    -best["validation"]["accuracy_pct"], best["validation"]["loss"]):
                best = {"model_state": state, "model_digest": digest, "model_spec": model_spec,
                        "layout": layout, "epoch": epoch + 1,
                        "validation": {"accuracy_pct": row["val_accuracy_pct"], "loss": row["val_loss"]}}
            saved = {"contract": full_contract, "next_epoch": epoch + 1, "history": history,
                     "model_state": state, "model_digest": digest, "model_spec": model_spec,
                     "layout": layout, "optimizer_state": _cpu(optimizer.state_dict()),
                     "scaler_state": scaler.state_dict(), "rng_state": io.rng_state(),
                     "generator_state": generator.get_state(), "best": best}
            store.commit(saved)
            atomic_json(directory / "status.json", {"state": "running", "completed_epochs": epoch + 1,
                                                    "planned_epochs": spec.epochs})
            print(f"{directory.name} {epoch + 1}/{spec.epochs} val={row['val_accuracy_pct']:.3f}% "
                  f"train={train_seconds:.1f}s skips={skipped}", flush=True)
        complete = len(history) == spec.epochs
        if teacher is not None and (io.model_state_identity(teacher.state_dict()) != teacher_digest
                                    or any(p.grad is not None for p in teacher.parameters())):
            raise ValueError("고정 Teacher가 변경되었습니다.")
        result = {"state": "complete" if complete else "paused", "completed_epochs": len(history),
                  "planned_epochs": spec.epochs, "contract": full_contract}
        if complete:
            best_ref = save_tensor_file(directory / "best.pt", best)
            last = {k: saved[k] for k in ("model_state", "model_digest", "model_spec", "layout")}
            last_ref = save_tensor_file(directory / "last_model.pt", last)
            result.update(best=best_ref, last=last_ref, selected_epoch=best["epoch"],
                          validation=best["validation"], model_digest=best["model_digest"])
            atomic_json(directory / "COMPLETE.json", result)
        atomic_json(directory / "status.json", {k: v for k, v in result.items() if k != "contract"})
        return result
