"""Команда навчання ЛР3: поділ → перевірки пп. 1–2 → сім запусків → вибір і lab3_model.pt.
Test не використовується (він завантажується лише в analyze.py)."""

import argparse

import checks
import runs
import split

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="тека з seg_train/ і seg_test/")
    data_dir = parser.parse_args().data

    print("=== Поділ ===")
    split.main(data_dir)
    print("\n=== Перевірки пп. 1–2 ===")
    if not checks.main(data_dir):
        raise SystemExit("Перевірки не збіглися з очікуваним — до навчання не переходимо.")
    print("\n=== Сім запусків (п. 3) і вибір (п. 5) ===")
    runs.main(data_dir)
