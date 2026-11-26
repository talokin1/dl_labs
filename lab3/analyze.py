"""Команда аналізу ЛР3: перевірка хешу split.csv у журналах; зі збережених журналів — таблиця
семи запусків, криві, розклад ефектів, перевірка вибору; потім ОДНОРАЗОВА тестова оцінка
lab3_model.pt на CPU, матриця плутанини, п'ять характерних помилок."""

import argparse
import json
import math

import matplotlib
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.metrics import confusion_matrix
from torchvision.models import resnet18

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (CLASSES, FIG_DIR, IMG_SIZE, MODEL_PATH, RUNS_DIR, macro_f1, make_eval_loader,
                    predict_logits, select_run, split_sha256)
from runs import RUNS, run_name

# Категоріальні кольори закріплені за режимом (не за рангом); зерно — тип лінії й маркер.
REGIME_COLOR = {"scratch": "#2a78d6", "frozen": "#eb6834", "unfreeze": "#1baf7a"}
SEED_STYLE = {1: ("-", "o"), 2: ("--", "s"), 3: (":", "^")}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED)


# ---------- Журнали ----------

def load_logs():
    logs = {}
    for regime, seed in RUNS:
        path = RUNS_DIR / run_name(regime, seed) / "run.json"
        logs[(regime, seed)] = json.loads(path.read_text(encoding="utf-8"))
    return logs


def check_split_hash(logs):
    """Хеш split.csv однаковий у всіх семи журналах і збігається з поточним — інакше зупинка."""
    current = split_sha256()
    hashes = {run_name(*k): log["split_csv_sha256"] for k, log in logs.items()}
    print(f"SHA-256 поточного split.csv: {current}")
    bad = {name: h for name, h in hashes.items() if h != current}
    if bad:
        raise SystemExit(f"ПОМИЛКА: хеш split.csv у журналах не збігається з поточним: {bad}")
    print("Хеш split.csv однаковий у всіх 7 журналах і збігається з поточним: так")


def runs_table(logs):
    print("\n| # | Режим | Зерно | Втрата train, епоха 8 | macro-F1 validation, епоха 8 | Час навчання, с |")
    print("|---|---|---|---|---|---|")
    for i, ((regime, seed), log) in enumerate(logs.items(), 1):
        print(f"| {i} | {regime} | {seed} | {log['final_train_loss']:.4f} | "
              f"{log['final_val_macro_f1']:.4f} | {log['train_time_s']:.1f} |")
    print("\nКоміт коду й незакомічені зміни в журналах:")
    for (regime, seed), log in logs.items():
        g = log["git"]
        print(f"  {run_name(regime, seed)}: {g['commit']}, незакомічені зміни: {g['uncommitted_changes']}; "
              f"пристрій {log['environment']['device']} ({log['environment']['device_name']})")


def curves_figure(logs):
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(12, 4.6))
    for (regime, seed), log in logs.items():
        epochs = [h["epoch"] for h in log["history"]]
        ls, marker = SEED_STYLE[seed]
        kw = dict(color=REGIME_COLOR[regime], linestyle=ls, marker=marker, markersize=6,
                  linewidth=2, label=f"{regime}, зерно {seed}")
        ax_loss.plot(epochs, [h["train_loss"] for h in log["history"]], **kw)
        ax_f1.plot(epochs, [h["val_macro_f1"] for h in log["history"]], **kw)
    ax_loss.set(title="Втрата на train", xlabel="епоха", ylabel="крос-ентропія")
    ax_f1.set(title="macro-F1 на validation", xlabel="епоха", ylabel="macro-F1", ylim=(0, 1))
    for ax in (ax_loss, ax_f1):
        style_axes(ax)
        ax.set_xticks(range(1, 9))
    handles, labels = ax_f1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path = FIG_DIR / "curves.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"\nКриві семи запусків: {path.relative_to(FIG_DIR.parent)}")


def effects(results):
    """П. 4: F̄_r, R_r, R = max(R_frozen, R_unfreeze), Δ_pre, Δ_unf і вердикт за |Δ| ≤ R."""
    f = {r: [results[(r, s)] for s in (1, 2, 3)] for r in ["frozen", "unfreeze"]}
    mean = {r: float(np.mean(v)) for r, v in f.items()}
    rng = {r: max(v) - min(v) for r, v in f.items()}
    R = max(rng.values())
    d_pre = mean["frozen"] - results[("scratch", 1)]
    d_unf = mean["unfreeze"] - mean["frozen"]

    def verdict(d):
        return ("|Δ| ≤ R: різниця не відрізняється від розкиду, результату немає" if abs(d) <= R
                else "|Δ| > R: ефект вартий перевірки, але не доведений")

    print("\n| Величина | Значення |")
    print("|---|---|")
    print(f"| F_scratch,1 | {results[('scratch', 1)]:.4f} |")
    for r in ["frozen", "unfreeze"]:
        print(f"| F̄_{r}, R_{r} | {mean[r]:.4f}, {rng[r]:.4f} |")
    print(f"| R | {R:.4f} |")
    print(f"| Δ_pre | {d_pre:+.4f} ({d_pre * 100:+.2f} п. macro-F1) |")
    print(f"| Δ_unf | {d_unf:+.4f} ({d_unf * 100:+.2f} п. macro-F1) |")
    print(f"\nΔ_pre + Δ_unf = F̄_unfreeze − F_scratch,1 = {d_pre + d_unf:+.4f}")
    print(f"Вердикт Δ_pre: |{d_pre:+.4f}| vs R = {R:.4f} → {verdict(d_pre)}")
    print(f"Вердикт Δ_unf: |{d_unf:+.4f}| vs R = {R:.4f} → {verdict(d_unf)}")
    return R, d_unf


def check_selection(data_dir, results, R, d_unf):
    """lab3_model.pt відповідає правилу вибору п. 5 за збереженими журналами."""
    regime, seed, means = select_run(results)
    print("\nСереднє macro-F1 validation за режимами (для scratch — єдине значення):")
    for r, m in means.items():
        print(f"  {r}: {m:.4f}")
    print(f"За правилом вибору: {run_name(regime, seed)} (F = {results[(regime, seed)]:.4f})")
    if abs(d_unf) <= R:
        print("  |Δ_unf| ≤ R: вибір між frozen і unfreeze визначив шум.")

    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    print(f"{MODEL_PATH.name}: regime={ckpt['regime']}, seed={ckpt['seed']}, "
          f"classes={ckpt['classes']}, img_size={ckpt['img_size']}")
    ok = (ckpt["regime"] == regime and ckpt["seed"] == seed and ckpt["classes"] == CLASSES
          and ckpt["img_size"] == IMG_SIZE)

    # Ваги справді належать вибраному запуску: логіти validation відтворюють збережені.
    model = resnet18()
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    val_logits, _ = predict_logits(model, make_eval_loader(data_dir, "validation"))
    saved = np.load(RUNS_DIR / run_name(regime, seed) / "val_logits.npy")
    diff = float(np.abs(val_logits - saved).max())
    ok &= diff < 1e-4
    print(f"max |логіти validation − збережені val_logits.npy| = {diff:.2e}")
    print(f"lab3_model.pt відповідає правилу вибору: {'так' if ok else 'НІ'}")
    if not ok:
        raise SystemExit("ПОМИЛКА: lab3_model.pt не відповідає правилу вибору.")
    return model, results[(regime, seed)]


# ---------- Test: один раз, на CPU ----------

def test_evaluation(data_dir, model, f_selected):
    loader = make_eval_loader(data_dir, "test")  # test завантажується лише тут
    logits, labels = predict_logits(model, loader)
    pred = logits.argmax(1)
    n = len(labels)
    f1 = macro_f1(labels, logits)
    p = float((pred == labels).mean())
    se = math.sqrt(p * (1 - p) / n)
    print(f"\nTest (CPU, n = {n}): macro-F1 = {f1:.4f}, accuracy p = {p:.4f}, "
          f"SE = √(p(1−p)/n) = {se:.4f} ({se * 100:.2f} п.)")
    print(f"macro-F1 test − F вибраного запуску на validation = {f1 - f_selected:+.4f}")

    cm = confusion_matrix(labels, pred, labels=list(range(len(CLASSES))))
    print("\nМатриця плутанини (рядки — справжній клас, стовпці — передбачений):")
    print("| справжній \\ передбачений | " + " | ".join(CLASSES) + " |")
    print("|---" * (len(CLASSES) + 1) + "|")
    for k, row in enumerate(cm):
        print(f"| {CLASSES[k]} | " + " | ".join(str(v) for v in row) + " |")
    confusion_figure(cm)
    return logits, labels, pred, cm, loader.dataset


def confusion_figure(cm):
    cmap = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#86b6ef", "#2a78d6", "#104281"])
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    im = ax.imshow(cm, cmap=cmap)
    for t in range(len(CLASSES)):
        for p in range(len(CLASSES)):
            ax.text(p, t, cm[t, p], ha="center", va="center", fontsize=10,
                    color="white" if cm[t, p] > cm.max() * 0.5 else INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="передбачений клас", ylabel="справжній клас", title="Матриця плутанини на test")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = FIG_DIR / "confusion.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Рисунок матриці плутанини: {path.relative_to(FIG_DIR.parent)}")


def pick_errors(cm, labels, pred, files):
    """П'ять найчастіших позадіагональних пар (за рівності — за індексом справжнього, потім
    передбаченого класу); для кожної — перший за іменем (як рядок) файл з такою помилкою.
    Якщо пар менше п'яти — другі файли пар у тому самому порядку, потім треті, і так далі.
    Повертає [(номер файлу в парі, ранг пари, індекс прикладу, кількість таких помилок)]."""
    pairs = sorted(((cm[t, p], t, p) for t in range(len(CLASSES)) for p in range(len(CLASSES))
                    if t != p and cm[t, p] > 0), key=lambda c: (-c[0], c[1], c[2]))[:5]
    candidates = []
    for rank, (count, t, p) in enumerate(pairs):
        idx = [i for i in range(len(labels)) if labels[i] == t and pred[i] == p]
        idx.sort(key=lambda i: files[i])
        candidates += [(k, rank, i, int(count)) for k, i in enumerate(idx)]
    return sorted(candidates)[:5]


def five_errors(logits, labels, pred, cm, dataset):
    chosen = pick_errors(cm, labels, pred, dataset.files)

    z = logits - logits.max(1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    print("\n| Справжній клас | Передбачений клас | Імовірність передбаченого класу | "
          "Кількість таких помилок у test | Файл |")
    print("|---|---|---|---|---|")
    for _, _, i, count in chosen:
        print(f"| {CLASSES[labels[i]]} | {CLASSES[pred[i]]} | {probs[i, pred[i]]:.3f} | {count} | "
              f"{dataset.files[i]} |")

    fig, axes = plt.subplots(1, len(chosen), figsize=(3.2 * len(chosen), 3.9))
    for ax, (_, _, i, _) in zip(np.atleast_1d(axes), chosen):
        with Image.open(dataset.paths[i]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"{dataset.files[i]}\nсправжній: {CLASSES[labels[i]]}\n"
                     f"передбачений: {CLASSES[pred[i]]} ({probs[i, pred[i]]:.2f})", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    path = FIG_DIR / "errors.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Рисунок п'яти помилок: {path.relative_to(FIG_DIR.parent)}")


def main(data_dir):
    FIG_DIR.mkdir(exist_ok=True)
    logs = load_logs()
    check_split_hash(logs)
    runs_table(logs)
    curves_figure(logs)
    results = {k: log["final_val_macro_f1"] for k, log in logs.items()}
    R, d_unf = effects(results)
    model, f_selected = check_selection(data_dir, results, R, d_unf)
    logits, labels, pred, cm, dataset = test_evaluation(data_dir, model, f_selected)
    five_errors(logits, labels, pred, cm, dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="тека з seg_train/ і seg_test/")
    main(parser.parse_args().data)
