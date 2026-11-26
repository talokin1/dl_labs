"""Поділ набору за процедурою умови → split.csv і контрольна таблиця «кількість / сума»."""

import argparse
import csv
from pathlib import Path

import numpy as np

from common import CLASSES, PART_DIR, SPLIT_CSV, fmt_int

PARTS = ["train", "validation", "test"]
TRAIN_PER_CLASS = 200

# Контрольна таблиця з умови: (кількість, сума числових імен файлів).
EXPECTED = {
    "buildings": {"train": (200, 1996761), "validation": (218, 4837323), "test": (219, 4837559)},
    "forest": {"train": (200, 2032625), "validation": (237, 5276962), "test": (237, 5291326)},
    "glacier": {"train": (200, 2183923), "validation": (276, 6135652), "test": (277, 6157250)},
    "mountain": {"train": (200, 1950345), "validation": (262, 5789535), "test": (263, 5849765)},
    "sea": {"train": (200, 1987613), "validation": (255, 5655068), "test": (255, 5668011)},
    "street": {"train": (200, 1841817), "validation": (250, 5541845), "test": (251, 5547533)},
}
EXPECTED_TOTAL = {"train": (1200, 11993084), "validation": (1498, 33236385), "test": (1502, 33351444)}


def sorted_files(folder):
    # Сортування як рядків: 0.jpg, 10006.jpg, 1001.jpg, … (так само, як ImageFolder).
    # Лише .jpg: службові файли ОС (.DS_Store на macOS, Thumbs.db на Windows) зсунули б поділ.
    return sorted(p.name for p in folder.iterdir() if p.suffix.lower() == ".jpg")


def make_split(data_dir):
    data_dir = Path(data_dir)
    rows = []

    # train: ОДИН генератор на всі класи, класи у фіксованому порядку.
    rng = np.random.default_rng(0)
    for label in CLASSES:
        files = sorted_files(data_dir / PART_DIR["train"] / label)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        rows += [(files[i], label, "train") for i in idx[:TRAIN_PER_CLASS]]

    # validation і test: НОВИЙ генератор, теж один на всі класи seg_test.
    rng = np.random.default_rng(0)
    for label in CLASSES:
        files = sorted_files(data_dir / PART_DIR["test"] / label)
        n = len(files)
        idx = np.arange(n)
        rng.shuffle(idx)
        cut = n // 2
        rows += [(files[i], label, "validation") for i in idx[:cut]]
        rows += [(files[i], label, "test") for i in idx[cut:]]

    # lineterminator="\n" — щоб байти файлу (і його SHA-256) не залежали від ОС.
    with open(SPLIT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "label", "part"])
        w.writerows(rows)
    return rows


def control_table(rows):
    """Друкує «кількість / сума» поруч з еталоном; повертає True, якщо все збіглося."""
    def cell(count_sum):
        return f"{count_sum[0]} / {fmt_int(count_sum[1])}"

    def stats(label=None, part=None):
        names = [int(Path(f).stem) for f, l, p in rows
                 if (label is None or l == label) and p == part]
        return len(names), sum(names)

    print("| Клас | Частина | Наш поділ | Еталон умови | Збіг |")
    print("|---|---|---|---|---|")
    all_ok = True
    for label in CLASSES + ["Разом"]:
        for part in PARTS:
            if label == "Разом":
                ours, ref = stats(None, part), EXPECTED_TOTAL[part]
            else:
                ours, ref = stats(label, part), EXPECTED[label][part]
            ok = ours == ref
            all_ok &= ok
            print(f"| {label} | {part} | {cell(ours)} | {cell(ref)} | {'так' if ok else 'НІ'} |")

    # Жоден файл не входить у дві частини (імена в наборі унікальні).
    names = [f for f, _, _ in rows]
    disjoint = len(names) == len(set(names))
    print(f"\nУсі 18 клітинок і рядок «Разом» збігаються з еталоном: {'так' if all_ok else 'НІ'}")
    print(f"Жоден файл не входить у дві частини: {'так' if disjoint else 'НІ'} "
          f"({len(names)} рядків, {len(set(names))} унікальних імен)")
    return all_ok and disjoint


def main(data_dir):
    rows = make_split(data_dir)
    print(f"Збережено {SPLIT_CSV.name}: {len(rows)} рядків\n")
    if not control_table(rows):
        raise SystemExit("Поділ не збігається з контрольною таблицею умови — далі не йдемо.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="тека з seg_train/ і seg_test/")
    main(parser.parse_args().data)
