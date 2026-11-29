"""Спільні означення ЛР4: дані з поділу ЛР3, модель, сесії ONNX Runtime, метрики, середовище."""

import csv
import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms as T

# Консоль Windows за замовчуванням не друкує кирилицю (cp1252).
sys.stdout.reconfigure(encoding="utf-8")

LAB_DIR = Path(__file__).resolve().parent
FP32_ONNX = LAB_DIR / "lab4_fp32.onnx"
PREP_ONNX = LAB_DIR / "lab4_prep.onnx"
INT8_ONNX = LAB_DIR / "lab4_int8.onnx"
INT8_PT_ONNX = LAB_DIR / "lab4_int8_per_tensor.onnx"
RESULTS_JSON = LAB_DIR / "lab4_results.json"

# Фіксований порядок класів ЛР3 (індекси 0–5).
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
PART_DIR = {"train": Path("seg_train/seg_train"), "test": Path("seg_test/seg_test")}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Контрольні числа умови: (кількість, сума числових імен файлів).
SPLIT_CONTROL = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
CALIB_SIZE = 200
CALIB_CONTROL_SUM = 1_921_470
CALIB_CONTROL_CLASSES = {"buildings": 40, "forest": 35, "glacier": 36,
                         "mountain": 33, "sea": 29, "street": 27}

EVAL_BATCH = 64


def fmt_int(n):
    """20057 → «20 057» (розділювач тисяч — пробіл, як у таблицях умови)."""
    return f"{n:,}".replace(",", " ")


def name_sum(rows):
    return sum(int(Path(r["file"]).stem) for r in rows)


# ---------- Поділ і дані ----------

def read_split(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def eval_transform(img_size):
    """Перетворення test ЛР3; у ЛР4 — для всіх зображень (і калібрувальних, і тестових)."""
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def load_images(data_dir, part, rows, img_size):
    """Масив float32 (N, 3, H, W) і мітки у порядку rows."""
    tf = eval_transform(img_size)
    xs = np.empty((len(rows), 3, img_size, img_size), dtype=np.float32)
    for i, r in enumerate(rows):
        with Image.open(Path(data_dir) / PART_DIR[part] / r["label"] / r["file"]) as img:
            xs[i] = tf(img.convert("RGB")).numpy()
    ys = np.array([CLASSES.index(r["label"]) for r in rows], dtype=np.int64)
    return xs, ys


def calibration_rows(split_rows):
    """Пункт 2: 1200 рядків train, відсортованих за іменем як рядки, і
    idx = default_rng(0).permutation(1200)[:200] у цьому відсортованому списку."""
    train = sorted((r for r in split_rows if r["part"] == "train"), key=lambda r: r["file"])
    idx = np.random.default_rng(0).permutation(len(train))[:CALIB_SIZE]
    return [train[i] for i in idx]


# ---------- Модель ----------

def load_torch_model(path):
    """Модель ЛР3: resnet18(weights=None), fc = Linear(512, 6), state_dict, eval()."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def make_session(path):
    """Сесія за таблицею фіксованих налаштувань: CPU, 1 + 1 потік, рівень оптимізації графа
    за замовчуванням. Ті самі налаштування — для якості й для затримки (лекція 9, Блок 3, п. 2)."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def onnx_logits(sess, xs):
    """Логіти сесії для всіх зображень пакетами по 64 у порядку xs."""
    out = [sess.run(["logits"], {"input": xs[i:i + EVAL_BATCH]})[0]
           for i in range(0, len(xs), EVAL_BATCH)]
    return np.concatenate(out)


@torch.no_grad()
def torch_logits(model, xs):
    out = [model(torch.from_numpy(xs[i:i + EVAL_BATCH])).numpy()
           for i in range(0, len(xs), EVAL_BATCH)]
    return np.concatenate(out)


def macro_f1(ys, pred):
    return float(f1_score(ys, pred, average="macro", labels=list(range(len(CLASSES)))))


# ---------- Середовище ----------

def cpu_name():
    try:
        if sys.platform == "win32":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def on_ac_power():
    """Чи підключено живлення (лише Windows; на інших ОС — None)."""
    if sys.platform != "win32":
        return None

    class SystemPowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                    ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

    st = SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
        return None
    return {0: False, 1: True}.get(st.ACLineStatus)


def environment():
    import onnx
    return {
        "cpu": cpu_name(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "batch_size_latency": 1,
        "on_ac_power": on_ac_power(),
    }
