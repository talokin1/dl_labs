"""П. 3 і вибір п. 5: сім запусків за протоколом, журнали runs/<режим>_seed<зерно>/,
вибір конфігурації за validation і збереження lab3_model.pt. Test тут не використовується."""

import argparse
import json
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import torchvision

from common import (CLASSES, DEVICE, EPOCHS, EVAL_BATCH, EVAL_MODULES, EVAL_TF, IMG_SIZE, LAB_DIR,
                    MEAN, MODEL_PATH, RUNS_DIR, STD, TRAIN_BATCH, TRAIN_TF, TRAINABLE, build_model,
                    macro_f1, make_eval_loader, make_train_loader, predict_logits, select_run,
                    set_train_mode, split_sha256)

# Сім запусків п. 3: (режим, зерно).
RUNS = [("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3),
        ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3)]


def run_name(regime, seed):
    return f"{regime}_seed{seed}"


def git_info():
    """Хеш коміту й позначка незакомічених змін у коді ЛР3 (лекція 8, Блок 5)."""
    def git(*args):
        out = subprocess.run(["git", *args], cwd=LAB_DIR, capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else None
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--", "*.py", "pyproject.toml", "uv.lock")
    return {"commit": commit, "uncommitted_changes": None if status is None else bool(status)}


def config(model, opt, regime, seed, steps_per_epoch):
    """Усі налаштування розділів «Перетворення», «Модель і режими», «Цикл навчання»,
    включно з тими, що лишилися за замовчуванням."""
    return {
        "regime": regime,
        "seed": seed,
        "transforms": {"train": repr(TRAIN_TF), "validation_test": repr(EVAL_TF),
                       "mean": MEAN, "std": STD, "img_size": IMG_SIZE},
        "model": {
            "arch": "torchvision.models.resnet18",
            "weights": None if regime == "scratch" else "ResNet18_Weights.IMAGENET1K_V1",
            "fc": repr(model.fc),
            "trainable_modules": TRAINABLE[regime],
            "eval_modules_during_training": EVAL_MODULES[regime],
            "params_total": sum(p.numel() for p in model.parameters()),
            "params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "batchnorm": {"momentum": model.bn1.momentum, "eps": model.bn1.eps},
        },
        "optimizer": {
            "type": type(opt).__name__,
            "groups": [{**{k: v for k, v in g.items() if k != "params"},
                        "numel": sum(p.numel() for p in g["params"])} for g in opt.param_groups],
        },
        "loop": {
            "epochs": EPOCHS,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": EPOCHS * steps_per_epoch,
            "train_loader": {"batch_size": TRAIN_BATCH, "shuffle": True, "drop_last": False,
                             "num_workers": 0, "generator": None, "sampler": None},
            "eval_loader": {"batch_size": EVAL_BATCH, "shuffle": False, "num_workers": 0},
            "loss": "CrossEntropyLoss(reduction='mean', label_smoothing=0.0, weight=None)",
            "lr_scheduler": None, "grad_clip": None, "mixed_precision": False,
            "early_stopping": None, "checkpoint_selection": "ваги після останньої (8-ї) епохи",
            "dtype": "float32",
        },
    }


def environment():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "device": DEVICE,
        "device_name": platform.processor() or platform.machine(),
        "torch_num_threads": torch.get_num_threads(),
        "platform": platform.platform(),
    }


def train_run(data_dir, regime, seed, val_loader):
    model, opt = build_model(regime, seed)  # кроки 1–5
    train_loader = make_train_loader(data_dir)
    loss_fn = torch.nn.CrossEntropyLoss()
    n_train = len(train_loader.dataset)
    history = []
    train_time = val_time = 0.0

    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        set_train_mode(model, regime)  # на початку кожної епохи
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)  # L_b·|b|, втрата пакета до кроку оптимізатора
        train_time += time.perf_counter() - t0

        t0 = time.perf_counter()
        val_logits, val_labels = predict_logits(model, val_loader)  # eval() + no_grad
        val_time += time.perf_counter() - t0
        f1 = macro_f1(val_labels, val_logits)
        history.append({"epoch": epoch, "train_loss": total / n_train, "val_macro_f1": f1})
        print(f"  епоха {epoch}: втрата train {total / n_train:.4f}, macro-F1 validation {f1:.4f}",
              flush=True)

    log = {
        **config(model, opt, regime, seed, len(train_loader)),
        "git": git_info(),
        "split_csv_sha256": split_sha256(),
        "environment": environment(),
        "history": history,
        "final_val_macro_f1": history[-1]["val_macro_f1"],
        "final_train_loss": history[-1]["train_loss"],
        "train_time_s": train_time,          # лише кроки навчання (8 епох)
        "val_time_s": val_time,              # оцінювання validation після кожної епохи
        "command": " ".join(sys.argv),
    }
    run_dir = RUNS_DIR / run_name(regime, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    # Логіти validation після 8-ї епохи: 1498 × 6 у порядку рядків validation у split.csv.
    np.save(run_dir / "val_logits.npy", val_logits)
    # Ваги кожного запуску — лише локально (runs/*/model.pt у .gitignore), до вибору п. 5.
    torch.save(model.state_dict(), run_dir / "model.pt")
    return log


def main(data_dir):
    val_loader = make_eval_loader(data_dir, "validation")
    results = {}
    for i, (regime, seed) in enumerate(RUNS, 1):
        print(f"Запуск {i}/7: {run_name(regime, seed)}", flush=True)
        log = train_run(data_dir, regime, seed, val_loader)
        results[(regime, seed)] = log["final_val_macro_f1"]
        print(f"  час навчання {log['train_time_s']:.1f} с, validation {log['val_time_s']:.1f} с\n")

    # П. 5: вибір лише за validation (правило — у common.select_run).
    regime, seed, means = select_run(results)
    for r, m in means.items():
        print(f"середнє macro-F1 validation, {r}: {m:.4f}")
    print(f"Вибрано: {run_name(regime, seed)} (F = {results[(regime, seed)]:.4f})")
    state_dict = torch.load(RUNS_DIR / run_name(regime, seed) / "model.pt", map_location="cpu")
    torch.save({"state_dict": state_dict, "regime": regime, "seed": seed,
                "classes": CLASSES, "img_size": IMG_SIZE}, MODEL_PATH)
    print(f"Збережено {MODEL_PATH.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="тека з seg_train/ і seg_test/")
    main(parser.parse_args().data)
