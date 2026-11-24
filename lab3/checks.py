"""Перевірки пп. 1–2 умови: пакет після перетворень, L0, параметри й групи оптимізатора,
що змінюється за 5 кроків, дослід із навмисною помилкою (model.train() замість set_train_mode)."""

import argparse
import itertools
import math

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (CLASSES, EVAL_MODULES, FIG_DIR, MEAN, REGIMES, STD, TOP_MODULES,
                    TRAIN_BATCH, build_model, fmt_int, make_train_loader, set_train_mode)

CHECK_SEED = 1  # кожна перевірка — новий екземпляр моделі зі зерном 1
N_STEPS = 5
# Таблиця режимів умови: параметрів, що навчаються, і групи AdamW (назва, параметрів, lr).
EXPECTED_TRAINABLE = {"scratch": 11179590, "frozen": 3078, "unfreeze": 8396806}
EXPECTED_GROUPS = {
    "scratch": [("all", 11179590, 3e-3)],
    "frozen": [("fc", 3078, 3e-3)],
    "unfreeze": [("fc", 3078, 3e-3), ("layer4", 8393728, 3e-4)],
}
EXPECTED_TOTAL = 11179590

# Прогноз записано ДО першого запуску досліду (друкується перед ним).
BN_PREDICTION = """\
Прогноз (записано до запуску): у режимі frozen з model.train() замість set_train_mode
- параметри замороженого кістяка (conv1, bn1, layer1–layer4: ваги згорток, γ і β BN) НЕ зміняться:
  у них requires_grad=False і їх немає в оптимізаторі; зміняться лише параметри fc;
- ковзні статистики BN (running_mean, running_var) ЗМІНЯТЬСЯ в bn1 і в усіх layer1–layer4:
  у режимі train кожен BN на прямому проході оновлює їх за поточним пакетом,
  μ̂ ← 0,9·μ̂ + 0,1·μ_B, незалежно від requires_grad (лекція 5, Блок 7 і Б5);
  за 5 кроків статистики ImageNet зсунуться на частку 1 − 0,9⁵ ≈ 0,41 у бік статистик цільових пакетів;
- з кривої втрати на train цього помітно НЕ було б: у режимі train BN нормує за статистиками
  самого пакета, втрата спадає «пристойно»; зсунуті ковзні статистики діють лише в eval(),
  тобто на validation/test (лекція 8, Блок 7, «Пастка з пакетною нормалізацією»)."""


def yes_no(flag):
    return "так" if flag else "ні"


# ---------- П. 1: пакет після перетворень ----------

def batch_figure(data_dir):
    torch.manual_seed(0)
    x, y = next(iter(make_train_loader(data_dir)))
    # Обернене нормування: x·std + mean — так, як зображення бачить модель після аугментацій.
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.6))
    for i, ax in enumerate(axes.flat):
        img = (x[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(CLASSES[y[i]], fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Перші 16 зображень навчального пакета після перетворень ({x.shape[2]}×{x.shape[3]})")
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / "batch.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Рисунок пакета: {path.relative_to(FIG_DIR.parent)}; форма пакета {tuple(x.shape)}")


# ---------- П. 1: початкова втрата ----------

def initial_loss(data_dir):
    print("\n| Режим | L0 | ln 6 | L0 − ln 6 | СКВ логітів |")
    print("|---|---|---|---|---|")
    for regime in ["scratch", "frozen"]:
        model, _ = build_model(regime, CHECK_SEED)
        loader = make_train_loader(data_dir)
        set_train_mode(model, regime)
        x, y = next(iter(loader))
        # Прямий прохід у режимі навчання оновлює ковзні статистики BN,
        # тому цей екземпляр моделі далі не використовується.
        with torch.no_grad():
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y).item()
        print(f"| {regime} | {loss:.4f} | {math.log(6):.4f} | {loss - math.log(6):+.4f} "
              f"| {logits.std().item():.3f} |")


# ---------- П. 2: параметри й групи оптимізатора ----------

def check_parameters():
    print("\n| Режим | Усього | requires_grad=True | Групи AdamW: параметрів, lr | Збігається з таблицею режимів |")
    print("|---|---|---|---|---|")
    all_ok = True
    for regime in REGIMES:
        model, opt = build_model(regime, CHECK_SEED)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        groups = [(g["name"], sum(p.numel() for p in g["params"]), g["lr"]) for g in opt.param_groups]
        # Жоден параметр із requires_grad=False не потрапив в оптимізатор.
        frozen_in_opt = sum(1 for g in opt.param_groups for p in g["params"] if not p.requires_grad)
        ok = (total == EXPECTED_TOTAL and trainable == EXPECTED_TRAINABLE[regime]
              and groups == EXPECTED_GROUPS[regime] and frozen_in_opt == 0)
        all_ok &= ok
        groups_txt = "; ".join(f"{n}: {fmt_int(k)}, {lr:g}" for n, k, lr in groups)
        print(f"| {regime} | {fmt_int(total)} | {fmt_int(trainable)} | {groups_txt} | {yes_no(ok)} |")
    print(f"Параметрів з requires_grad=False в оптимізаторі: 0 у всіх режимах — {yes_no(all_ok)}")
    return all_ok


# ---------- П. 2: що змінюється за 5 кроків ----------

def five_steps(model, opt, loader, train_mode):
    """train_mode викликається один раз, як на початку епохи; далі 5 кроків на перших 5 пакетах."""
    train_mode()
    losses = []
    for x, y in itertools.islice(loader, N_STEPS):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def module_changes(model, before):
    """Для кожного модуля верхнього рівня: чи змінився хоч один параметр і чи змінилася
    хоч одна ковзна статистика BN. Порівняння точне (torch.equal)."""
    after = model.state_dict()
    param_names = {n for n, _ in model.named_parameters()}
    result = {}
    for mod in TOP_MODULES:
        keys = [k for k in after if k.split(".")[0] == mod]
        params = any(not torch.equal(before[k], after[k]) for k in keys if k in param_names)
        stats = [k for k in keys if k.endswith(("running_mean", "running_var"))]
        bn = "немає BN" if not stats else yes_no(any(not torch.equal(before[k], after[k]) for k in stats))
        result[mod] = (yes_no(params), bn)
    return result


def expected_changes(model, eval_modules):
    """Очікування умови: модулі в eval() не змінюються зовсім; у решти змінюються параметри,
    а в тих, що містять BN, — і ковзні статистики."""
    result = {}
    for mod in TOP_MODULES:
        has_bn = any(isinstance(m, torch.nn.BatchNorm2d) for m in getattr(model, mod).modules())
        frozen = mod in eval_modules
        result[mod] = (yes_no(not frozen), yes_no(not frozen) if has_bn else "немає BN")
    return result


def print_change_table(regime, got, expected, match_header="Збігається з очікуваним"):
    print(f"\n| Режим | Модуль | Параметри змінилися | Ковзні статистики BN змінилися | {match_header} |")
    print("|---|---|---|---|---|")
    ok_all = True
    for mod in TOP_MODULES:
        ok = got[mod] == expected[mod]
        ok_all &= ok
        print(f"| {regime} | {mod} | {got[mod][0]} | {got[mod][1]} | {yes_no(ok)} |")
    return ok_all


def check_changes(data_dir):
    all_ok = True
    losses = {}
    for regime in ["frozen", "unfreeze"]:
        model, opt = build_model(regime, CHECK_SEED)
        loader = make_train_loader(data_dir)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        losses[regime] = five_steps(model, opt, loader, lambda: set_train_mode(model, regime))
        got = module_changes(model, before)
        all_ok &= print_change_table(regime, got, expected_changes(model, EVAL_MODULES[regime]))
    print(f"\nУсі рядки збігаються з очікуваним: {yes_no(all_ok)}")
    return all_ok, losses["frozen"]


def bn_experiment(data_dir, correct_losses):
    print("\nДослід із навмисною помилкою: frozen, model.train() замість set_train_mode\n")
    print(BN_PREDICTION)
    model, opt = build_model("frozen", CHECK_SEED)
    loader = make_train_loader(data_dir)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    bad_losses = five_steps(model, opt, loader, model.train)
    got = module_changes(model, before)
    # Прогноз: параметри — як у правильному frozen (лише fc), а ковзні статистики BN
    # змінюються всюди, де BN є (усі модулі в режимі train).
    predicted = {mod: (exp[0], "так" if exp[1] != "немає BN" else exp[1])
                 for mod, exp in expected_changes(model, EVAL_MODULES["frozen"]).items()}
    ok = print_change_table("frozen + model.train()", got, predicted, "Збігається з прогнозом")
    print(f"\nУсі рядки збігаються з прогнозом: {yes_no(ok)}")

    after = model.state_dict()
    for buf in ["running_mean", "running_var"]:
        key = f"layer1.0.bn1.{buf}"
        delta = (after[key] - before[key]).abs().max().item()
        print(f"max |Δ {key}| за {N_STEPS} кроків = {delta:.6f}")

    print("\nВтрата на train за 5 кроків (ті самі пакети, зерно 1):")
    print("| Крок | set_train_mode | model.train() |")
    print("|---|---|---|")
    for i, (a, b) in enumerate(zip(correct_losses, bad_losses), 1):
        print(f"| {i} | {a:.4f} | {b:.4f} |")
    return ok


def main(data_dir):
    print("П. 1. Пакет після перетворень")
    loader = make_train_loader(data_dir)
    print(f"Кроків за епоху: {len(loader)}; останній пакет: {len(loader.dataset) % TRAIN_BATCH} зображень")
    batch_figure(data_dir)

    print("\nП. 1. Початкова втрата L0 (зерно 1, перший пакет, після set_train_mode, no_grad)")
    initial_loss(data_dir)

    print("\nП. 2. Параметри й групи оптимізатора")
    ok_params = check_parameters()

    print("\nП. 2. Що змінилося за 5 кроків (set_train_mode)")
    ok_changes, frozen_losses = check_changes(data_dir)

    print()
    ok_bn = bn_experiment(data_dir, frozen_losses)

    all_ok = ok_params and ok_changes and ok_bn
    print(f"\nУсі перевірки пп. 1–2 збігаються з очікуваним: {yes_no(all_ok)}")
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="тека з seg_train/ і seg_test/")
    if not main(parser.parse_args().data):
        raise SystemExit("Перевірки не збіглися з очікуваним — до навчання не переходимо.")
