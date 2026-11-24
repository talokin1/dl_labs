"""Спільні означення ЛР3: шляхи, класи, поділ, перетворення, модель і режими навчання."""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import ResNet18_Weights, resnet18

# Консоль Windows за замовчуванням не друкує кирилицю (cp1252).
sys.stdout.reconfigure(encoding="utf-8")

LAB_DIR = Path(__file__).resolve().parent
SPLIT_CSV = LAB_DIR / "split.csv"
RUNS_DIR = LAB_DIR / "runs"
FIG_DIR = LAB_DIR / "figures"
MODEL_PATH = LAB_DIR / "lab3_model.pt"

# Фіксований порядок класів (індекси 0–5) з умови.
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
# Теки набору: train береться з seg_train, validation і test — дві половини seg_test.
PART_DIR = {
    "train": Path("seg_train/seg_train"),
    "validation": Path("seg_test/seg_test"),
    "test": Path("seg_test/seg_test"),
}

# Навчання і тестова оцінка — на CPU (встановлено CPU-збірку torch).
DEVICE = "cpu"

IMG_SIZE = 160
# Статистики ImageNet. Їх використовує і scratch, щоб режими відрізнялися лише
# ініціалізацією і тим, що навчається (лекція 8, Блок 6: невідповідність входу).
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

TRAIN_TF = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
EVAL_TF = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

EPOCHS = 8
TRAIN_BATCH = 32
EVAL_BATCH = 64
WEIGHT_DECAY = 1e-4

REGIMES = ["scratch", "frozen", "unfreeze"]
# Верхньорівневі модулі, параметри яких навчаються (requires_grad=True).
TRAINABLE = {
    "scratch": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"],
    "frozen": ["fc"],
    "unfreeze": ["layer4", "fc"],
}
# Модулі, що під час навчання мають бути в eval(): заморожений кістяк разом з BN
# (лекція 8, Блок 7, «Пастка з пакетною нормалізацією»; лекція 5, Б5).
EVAL_MODULES = {
    "scratch": [],
    "frozen": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    "unfreeze": ["conv1", "bn1", "layer1", "layer2", "layer3"],
}
# Модулі верхнього рівня ResNet-18, що мають параметри (лекція 7, Блок 5).
TOP_MODULES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]


# ---------- Поділ і дані ----------

def read_split():
    with open(SPLIT_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_sha256():
    """Хеш split.csv — запис версії даних (лекція 8, Блок 5, трекінг експериментів)."""
    return hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest()


class SplitDataset(Dataset):
    """Одна частина поділу (train / validation / test) у порядку рядків split.csv."""

    def __init__(self, data_dir, part, transform):
        rows = [r for r in read_split() if r["part"] == part]
        self.files = [r["file"] for r in rows]
        self.paths = [Path(data_dir) / PART_DIR[part] / r["label"] / r["file"] for r in rows]
        self.labels = [CLASSES.index(r["label"]) for r in rows]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            img = img.convert("RGB")
        return self.transform(img), self.labels[i]


def make_train_loader(data_dir):
    # Без власного generator: перемішування бере випадковість із глобального
    # генератора PyTorch, засіяного в build_model.
    return DataLoader(SplitDataset(data_dir, "train", TRAIN_TF), batch_size=TRAIN_BATCH,
                      shuffle=True, drop_last=False, num_workers=0)


def make_eval_loader(data_dir, part):
    return DataLoader(SplitDataset(data_dir, part, EVAL_TF), batch_size=EVAL_BATCH,
                      shuffle=False, num_workers=0)


# ---------- Модель і режими ----------

def build_model(regime, seed):
    """Кроки 1–5 умови: зерно, ResNet-18, нова голова, requires_grad, пристрій, оптимізатор."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    weights = None if regime == "scratch" else ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    for name, p in model.named_parameters():
        p.requires_grad = name.split(".")[0] in TRAINABLE[regime]
    model.to(DEVICE)
    return model, make_optimizer(model, regime)


def make_optimizer(model, regime):
    """AdamW лише з параметрами, що навчаються. У unfreeze — дискримінативні
    швидкості: кістяку вдесятеро менша, ніж голові (лекція 8, Блок 7)."""
    if regime == "scratch":
        groups = [{"name": "all", "params": list(model.parameters()), "lr": 3e-3}]
    elif regime == "frozen":
        groups = [{"name": "fc", "params": list(model.fc.parameters()), "lr": 3e-3}]
    else:
        groups = [{"name": "fc", "params": list(model.fc.parameters()), "lr": 3e-3},
                  {"name": "layer4", "params": list(model.layer4.parameters()), "lr": 3e-4}]
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def set_train_mode(model, regime):
    """Викликається на початку кожної епохи замість голого model.train().
    requires_grad=False не зупиняє оновлення ковзних статистик BN, тому
    заморожені модулі явно переводимо в eval() (лекція 8, Блок 7; лекція 5, Б5)."""
    model.train()
    for name in EVAL_MODULES[regime]:
        getattr(model, name).eval()


@torch.no_grad()
def predict_logits(model, loader):
    """Логіти й справжні мітки для всієї частини, у порядку завантажувача."""
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(DEVICE)).cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def macro_f1(labels, logits):
    return f1_score(labels, logits.argmax(1), average="macro", labels=list(range(len(CLASSES))))


def select_run(results):
    """Правило вибору п. 5 за validation. results: {(режим, зерно): F_{r,s}}.
    Режим з найбільшим середнім F̄_r (для scratch — його єдине значення),
    у ньому — запуск з найбільшим F_{r,s}. Повертає (режим, зерно, {режим: F̄_r})."""
    means = {r: float(np.mean([f for (rr, _), f in results.items() if rr == r])) for r in REGIMES}
    regime = max(REGIMES, key=means.get)
    seed = max((s for (r, s) in results if r == regime), key=lambda s: results[(regime, s)])
    return regime, seed, means


def fmt_int(n):
    """20057 → «20 057» (розділювач тисяч — пробіл, як у таблицях умови)."""
    return f"{n:,}".replace(",", " ")
