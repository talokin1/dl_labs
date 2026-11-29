"""ЛР4. FP32 проти INT8: єдина команда запуску.

Поділ і калібрувальна вибірка → експорт у ONNX і перевірка відповідності (п. 1) →
квантизація (п. 2) → якість і парне порівняння (п. 3) → дослід із потензорними вагами (п. 4) →
затримка (п. 5) → lab4_results.json.

    uv run --locked python lab4.py --data <НАБІР> [--model ../lab3/lab3_model.pt] [--split ../lab3/split.csv]
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quant_pre_process, quantize_static)

from common import (CALIB_CONTROL_CLASSES, CALIB_CONTROL_SUM, CALIB_SIZE, CLASSES, FP32_ONNX,
                    INT8_ONNX, INT8_PT_ONNX, LAB_DIR, PREP_ONNX, RESULTS_JSON, SPLIT_CONTROL,
                    calibration_rows, environment, fmt_int, load_images, load_torch_model,
                    macro_f1, make_session, name_sum, onnx_logits, read_split, torch_logits)

# Прогноз досліду п. 4. Записано після обчислення відношень r (вони друкуються перед ним)
# і до першої побудови lab4_int8_per_tensor.onnx; після запуску не виправляється.
PER_TENSOR_PREDICTION = """\
Прогноз (записано до запуску per_channel=False, за відношеннями r вище):
- потензорний крок коштує медіанному каналу log2(3,67) ≈ 1,9 біта, найгіршій згортці /conv1/Conv
  log2(6,67) ≈ 2,7 біта з восьми: ваги лишаються приблизно 5–6-бітними, жоден канал не «зникає»
  (для цього потрібне r порядку 100, як у MobileNetV3; лекція 9, Блок 5);
- згода з FP32 ВПАДЕ порівняно з поканальною INT8: шум ваг більший, і частина зображень біля межі
  рішення змінить клас; очікую падіння на 1–2 пункти, але згода лишиться вище 0,95;
- macro-F1 і accuracy НЕ зміняться понад шум: |b − c| ≤ 2√(b + c), бо зміни класів ідуть в обидва
  боки (частина виправляє помилки FP32, частина додає нові) і в b − c взаємно компенсуються."""

WARMUP, MEASURED, ROUNDS = 20, 100, 3


def section(title):
    print(f"\n=== {title} ===")


# ---------- Поділ і калібрувальна вибірка ----------

def check_split(rows):
    section("Контроль поділу ЛР3 (train і test)")
    print("| Частина | Кількість | Сума імен | Еталон умови | Збіг |\n|---|---|---|---|---|")
    out, ok_all = {}, True
    for part, (n_ref, s_ref) in SPLIT_CONTROL.items():
        part_rows = [r for r in rows if r["part"] == part]
        n, s = len(part_rows), name_sum(part_rows)
        ok = (n, s) == (n_ref, s_ref)
        ok_all &= ok
        out[part] = {"count": n, "name_sum": s, "matches": ok}
        print(f"| {part} | {n} | {fmt_int(s)} | {n_ref} / {fmt_int(s_ref)} | {'так' if ok else 'НІ'} |")
    print(f"Поділ збігається з контрольними числами: {'так' if ok_all else 'НІ'}")
    if not ok_all:
        raise SystemExit("Поділ не збігається з умовою: виправте split.csv у ЛР3.")
    return out


def check_calibration(cal_rows):
    section("П. 2. Калібрувальна вибірка (200 зображень train)")
    counts = {c: sum(r["label"] == c for r in cal_rows) for c in CLASSES}
    s = name_sum(cal_rows)
    ok = (len(cal_rows) == CALIB_SIZE and s == CALIB_CONTROL_SUM and counts == CALIB_CONTROL_CLASSES)
    print(f"Кількість: {len(cal_rows)} (еталон {CALIB_SIZE}); сума імен: {fmt_int(s)} "
          f"(еталон {fmt_int(CALIB_CONTROL_SUM)})")
    print("| Клас | Наша вибірка | Еталон |\n|---|---|---|")
    for c in CLASSES:
        print(f"| {c} | {counts[c]} | {CALIB_CONTROL_CLASSES[c]} |")
    print(f"Калібрувальна вибірка збігається з контрольними числами: {'так' if ok else 'НІ'}")
    if not ok:
        raise SystemExit("Калібрувальна вибірка не збігається з умовою.")
    parts = {r["part"] for r in cal_rows}
    print(f"Частини поділу у вибірці: {sorted(parts)} (test не використовується)")
    return {"count": len(cal_rows), "name_sum": s, "per_class": counts, "matches": ok,
            "parts": sorted(parts)}


# ---------- П. 1. Експорт і перевірка відповідності ----------

def export_fp32(model, img_size):
    """torch.onnx.export: dynamo=False, opset 17, вхід input, вихід logits, змінний пакет."""
    dummy = torch.zeros(1, 3, img_size, img_size)
    t0 = time.perf_counter()
    torch.onnx.export(model, (dummy,), str(FP32_ONNX), dynamo=False, opset_version=17,
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    return time.perf_counter() - t0


def op_counts(path):
    graph = onnx.load(str(path)).graph
    counts = {}
    for node in graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return counts


def check_export(model, xs, ys, ckpt, export_s):
    section("П. 1. Експорт у ONNX і перевірка відповідності")
    z_pt = torch_logits(model, xs)
    z_onnx = onnx_logits(make_session(FP32_ONNX), xs)
    max_diff = float(np.max(np.abs(z_onnx - z_pt)))
    agree = float(np.mean(z_onnx.argmax(1) == z_pt.argmax(1)))
    f1_pt, f1_onnx = macro_f1(ys, z_pt.argmax(1)), macro_f1(ys, z_onnx.argmax(1))
    ops = op_counts(FP32_ONNX)
    n_bn_torch = sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    n_conv_torch = sum(isinstance(m, torch.nn.Conv2d) for m in model.modules())
    print(f"Модель ЛР3: regime={ckpt['regime']}, seed={ckpt['seed']}, img_size={ckpt['img_size']}")
    print(f"Час експорту: {export_s:.2f} с")
    print("| Величина | Значення |\n|---|---|")
    print(f"| max abs(z_ONNX − z_PyTorch), 1502 × 6 | {max_diff:.2e} |")
    print(f"| Збіг argmax | {agree:.4f} |")
    print(f"| macro-F1 test, PyTorch | {f1_pt:.4f} |")
    print(f"| macro-F1 test, ONNX FP32 | {f1_onnx:.4f} |")
    print(f"| Вузлів Conv / BatchNormalization у графі ONNX | {ops.get('Conv', 0)} / "
          f"{ops.get('BatchNormalization', 0)} |")
    print(f"| Модулів Conv2d / BatchNorm2d у моделі PyTorch | {n_conv_torch} / {n_bn_torch} |")
    ok = (max_diff < 1e-3 and agree == 1.0 and f1_pt == f1_onnx
          and ops.get("Conv", 0) == 20 and ops.get("BatchNormalization", 0) == 0)
    print(f"Контроль (різниця < 1e-3, збіг 1.0000, однакові macro-F1, 20 Conv, 0 BN): "
          f"{'так' if ok else 'НІ'}")
    print("Типи вузлів графа FP32: " + ", ".join(f"{k} {v}" for k, v in sorted(ops.items())))
    return z_onnx, {"export_s": export_s, "max_abs_logit_diff": max_diff, "argmax_agreement": agree,
                    "macro_f1_pytorch": f1_pt, "macro_f1_onnx_fp32": f1_onnx,
                    "conv_nodes": ops.get("Conv", 0),
                    "batchnorm_nodes": ops.get("BatchNormalization", 0),
                    "op_counts": ops, "torch_conv2d": n_conv_torch, "torch_batchnorm2d": n_bn_torch,
                    "matches_control": ok}


# ---------- П. 2. Квантизація ----------

class CalibReader(CalibrationDataReader):
    """Подає калібрувальні зображення по одному, 1 × 3 × H × W."""

    def __init__(self, xs):
        self.xs, self.i = xs, 0

    def get_next(self):
        if self.i >= len(self.xs):
            return None
        x = self.xs[self.i:self.i + 1]
        self.i += 1
        return {"input": x}

    def rewind(self):
        self.i = 0


def preprocess():
    t0 = time.perf_counter()
    quant_pre_process(str(FP32_ONNX), str(PREP_ONNX), skip_symbolic_shape=True)
    return time.perf_counter() - t0


def quantize(xs_cal, out_path, per_channel):
    """quantize_static з фіксованими параметрами; змінюється лише per_channel (п. 4)."""
    t0 = time.perf_counter()
    quantize_static(str(PREP_ONNX), str(out_path), CalibReader(xs_cal),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, per_channel=per_channel,
                    calibrate_method=CalibrationMethod.MinMax)
    return time.perf_counter() - t0


# ---------- П. 3. Якість ----------

def quality_row(name, z, z_fp32, ys):
    pred, pred_fp32 = z.argmax(1), z_fp32.argmax(1)
    n = len(ys)
    right, right_fp32 = pred == ys, pred_fp32 == ys
    b = int(np.sum(right & ~right_fp32))   # варіант правий, FP32 помиляється
    c = int(np.sum(~right & right_fp32))   # навпаки
    d_acc = (b - c) / n
    se = math.sqrt(b + c) / n
    noise = abs(b - c) <= 2 * math.sqrt(b + c)
    return {"variant": name, "macro_f1": macro_f1(ys, pred), "accuracy": float(right.mean()),
            "agreement_with_fp32": float(np.mean(pred == pred_fp32)), "b": b, "c": c,
            "n": n, "delta_acc": d_acc, "se_delta_acc": se,
            "abs_b_minus_c": abs(b - c), "two_sqrt_b_plus_c": 2 * math.sqrt(b + c),
            "within_noise": noise,
            "changed_predictions": int(np.sum(pred != pred_fp32))}


def output_quant_range(path, z_fp32):
    """Діапазон, який калібрування MinMax задало для квантованого виходу logits (QUInt8),
    і скільки логітів FP32 на test виходять за нього (їх INT8 обрізає)."""
    model = onnx.load(str(path))
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    node = next(n for n in model.graph.node
                if n.op_type == "QuantizeLinear" and n.output[0].startswith("logits"))
    s, z = float(inits[node.input[1]]), int(inits[node.input[2]])
    lo, hi = s * (0 - z), s * (255 - z)
    below, above = int(np.sum(z_fp32 < lo)), int(np.sum(z_fp32 > hi))
    top_clipped = int(np.sum(z_fp32.max(1) > hi))
    print(f"Вихід logits у INT8: крок s = {s:.4f}, нульова точка {z}, представимий діапазон "
          f"[{lo:.2f}; {hi:.2f}]; логіти FP32 на test: [{z_fp32.min():.2f}; {z_fp32.max():.2f}], "
          f"нижче діапазону {below}, вище {above}, зображень з обрізаним найбільшим логітом {top_clipped}")
    return {"scale": s, "zero_point": z, "range": [lo, hi],
            "fp32_test_logit_range": [float(z_fp32.min()), float(z_fp32.max())],
            "n_below": below, "n_above": above, "images_with_top_logit_clipped": top_clipped}


def print_quality(rows):
    print("| Варіант | macro-F1 | accuracy | Згода з FP32 | b | c | Δacc | ± SE |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['variant']} | {r['macro_f1']:.4f} | {r['accuracy']:.4f} | "
              f"{r['agreement_with_fp32']:.4f} | {r['b']} | {r['c']} | {r['delta_acc']:+.4f} | "
              f"{r['se_delta_acc']:.4f} |")


def verdict(r):
    s = (f"{r['variant']}: змінено класів відносно FP32 {r['changed_predictions']} із {r['n']} "
         f"(з них b + c = {r['b'] + r['c']}); |b − c| = {r['abs_b_minus_c']} vs 2√(b + c) = "
         f"{r['two_sqrt_b_plus_c']:.2f} → ")
    if r["within_noise"]:
        return s + "різниця якості не відрізняється від шуму"
    side = "INT8 точніша" if r["b"] > r["c"] else "INT8 менш точна"
    return s + f"різниця відрізняється від шуму, напрям: {side} за FP32"


# ---------- П. 4. Діапазони каналів ----------

def channel_ranges(path):
    """Для кожного Conv: α_c = max|w| за вихідним каналом, r = max_c α_c / median_c α_c."""
    model = onnx.load(str(path))
    inits = {t.name: t for t in model.graph.initializer}
    out = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        w = numpy_helper.to_array(inits[node.input[1]])
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
        out.append({"node": node.name, "weight": node.input[1], "shape": list(w.shape),
                    "alpha_max": float(alpha.max()), "alpha_median": float(np.median(alpha)),
                    "alpha_min": float(alpha.min()),
                    "r": float(alpha.max() / np.median(alpha))})
    return out


def print_ranges(ranges):
    section("П. 4. Діапазони каналів ваг (граф lab4_fp32.onnx, після злиття з BN)")
    top = sorted(ranges, key=lambda d: -d["r"])
    print("| Згортка | Форма ваг | max α_c | median α_c | r | log2 r, біт |\n|---|---|---|---|---|---|")
    for d in top:
        print(f"| {d['node']} | {'×'.join(map(str, d['shape']))} | {d['alpha_max']:.4f} | "
              f"{d['alpha_median']:.4f} | {d['r']:.2f} | {math.log2(d['r']):.2f} |")
    med = float(np.median([d["r"] for d in ranges]))
    print(f"Три згортки з найбільшим r: " +
          "; ".join(f"{d['node']} {d['r']:.2f}" for d in top[:3]))
    print(f"Медіана r за {len(ranges)} згортками: {med:.2f}, тобто log2 r = {math.log2(med):.2f} біта")
    return {"convs": ranges, "top3": [d["node"] for d in top[:3]], "median_r": med,
            "median_r_bits": math.log2(med)}


# ---------- П. 5. Затримка ----------

def measure_latency(sessions, x):
    """Три раунди; у кожному спершу FP32, потім INT8; 20 прогрівальних викликів без запису,
    потім 100 вимірів. Вимір — один sess.run між двома perf_counter(), і нічого більше."""
    times = {name: [[] for _ in range(ROUNDS)] for name in sessions}
    for rnd in range(ROUNDS):
        for name, sess in sessions.items():
            feed = {"input": x}
            for _ in range(WARMUP):
                sess.run(None, feed)
            rec = times[name][rnd]
            for _ in range(MEASURED):
                t0 = time.perf_counter()
                sess.run(None, feed)
                t1 = time.perf_counter()
                rec.append(t1 - t0)
    return times


def summarize_latency(times, files):
    out = {}
    for name, rounds in times.items():
        ms = np.array(rounds) * 1e3          # (3, 100), мс
        out[name] = {"file": files[name].name, "file_bytes": files[name].stat().st_size,
                     "file_mb": files[name].stat().st_size / 1e6,
                     "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
                     "p50_by_round_ms": [float(np.percentile(r, 50)) for r in ms],
                     "p95_by_round_ms": [float(np.percentile(r, 95)) for r in ms],
                     "min_ms": float(ms.min()), "max_ms": float(ms.max()),
                     "n_measurements": int(ms.size),
                     "all_ms": [[float(v) for v in r] for r in ms]}
    return out


def print_latency(lat):
    print("| Варіант | Файл, МБ | p50, мс | p95, мс | p50 за раундами, мс |\n|---|---|---|---|---|")
    for name, d in lat.items():
        rounds = ", ".join(f"{v:.2f}" for v in d["p50_by_round_ms"])
        print(f"| {name} | {d['file_mb']:.2f} | {d['p50_ms']:.2f} | {d['p95_ms']:.2f} | {rounds} |")
    f, q = lat["FP32"], lat["INT8"]
    lo_f, hi_f = min(f["p50_by_round_ms"]), max(f["p50_by_round_ms"])
    lo_q, hi_q = min(q["p50_by_round_ms"]), max(q["p50_by_round_ms"])
    overlap = not (hi_q < lo_f or hi_f < lo_q)
    ratios = {"file_size_ratio_fp32_over_int8": f["file_bytes"] / q["file_bytes"],
              "speedup_p50": f["p50_ms"] / q["p50_ms"], "speedup_p95": f["p95_ms"] / q["p95_ms"],
              "p50_round_range_fp32_ms": [lo_f, hi_f], "p50_round_range_int8_ms": [lo_q, hi_q],
              "round_ranges_overlap": overlap, "latency_change_measured": not overlap}
    print(f"Розмір файлу FP32 / INT8: {ratios['file_size_ratio_fp32_over_int8']:.2f}×")
    print(f"Прискорення p50_FP32 / p50_INT8: {ratios['speedup_p50']:.2f}×; "
          f"за p95: {ratios['speedup_p95']:.2f}×")
    print(f"p50 за раундами: FP32 [{lo_f:.2f}, {hi_f:.2f}] мс, INT8 [{lo_q:.2f}, {hi_q:.2f}] мс → "
          f"відрізки {'перетинаються: зміну не виміряно' if overlap else 'не перетинаються: зміну затримки виміряно'}")
    return ratios


# ---------- Команда ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="тека з seg_train/ і seg_test/")
    ap.add_argument("--model", default=str(LAB_DIR.parent / "lab3" / "lab3_model.pt"))
    ap.add_argument("--split", default=str(LAB_DIR.parent / "lab3" / "split.csv"))
    args = ap.parse_args()

    results = {"command": "lab4.py " + " ".join(f"--{k} {v}" for k, v in vars(args).items()),
               "environment": environment()}
    section("Середовище")
    for k, v in results["environment"].items():
        print(f"{k}: {v}")

    rows = read_split(args.split)
    results["split"] = check_split(rows)
    test_rows = [r for r in rows if r["part"] == "test"]      # порядок як у split.csv
    cal_rows = calibration_rows(rows)
    results["calibration"] = check_calibration(cal_rows)

    model, ckpt = load_torch_model(args.model)
    if ckpt["classes"] != CLASSES:
        raise SystemExit(f"Порядок класів у моделі {ckpt['classes']} не збігається з ЛР3.")
    img_size = int(ckpt["img_size"])
    results["model"] = {"path": args.model, "regime": ckpt["regime"], "seed": ckpt["seed"],
                        "classes": ckpt["classes"], "img_size": img_size}

    xs, ys = load_images(args.data, "test", test_rows, img_size)
    xs_cal, _ = load_images(args.data, "train", cal_rows, img_size)

    # П. 1
    export_s = export_fp32(model, img_size)
    z_fp32, results["export"] = check_export(model, xs, ys, ckpt, export_s)

    # П. 2
    section("П. 2. Квантизація")
    prep_s = preprocess()
    quant_s = quantize(xs_cal, INT8_ONNX, per_channel=True)
    print(f"Час quant_pre_process: {prep_s:.2f} с; час quantize_static (з калібруванням на 200 "
          f"зображеннях): {quant_s:.2f} с; разом {prep_s + quant_s:.2f} с (експорт — {export_s:.2f} с)")
    ops_q = op_counts(INT8_ONNX)
    print("Типи вузлів графа INT8: " + ", ".join(f"{k} {v}" for k, v in sorted(ops_q.items())))
    results["quantization"] = {"preprocess_s": prep_s, "quantize_static_s": quant_s,
                               "export_s": export_s, "int8_op_counts": ops_q}

    # П. 3
    section("П. 3. Якість на test (n = 1502)")
    z_int8 = onnx_logits(make_session(INT8_ONNX), xs)
    q_fp32 = quality_row("FP32", z_fp32, z_fp32, ys)
    q_int8 = quality_row("INT8", z_int8, z_fp32, ys)
    print_quality([q_fp32, q_int8])
    print(verdict(q_int8))
    p = q_fp32["accuracy"]
    se_single = math.sqrt(p * (1 - p) / len(ys))
    print(f"SE(Δacc) парна = √(b + c)/n = {q_int8['se_delta_acc']:.4f}; SE однієї моделі "
          f"√(p(1−p)/n) = {se_single:.4f} (p = {p:.4f}); відношення {se_single / max(q_int8['se_delta_acc'], 1e-12):.1f}×")
    d = np.abs(z_int8 - z_fp32)
    print(f"abs(z_INT8 − z_FP32): макс. {d.max():.4f}, середня {d.mean():.4f}, медіана {np.median(d):.4f}")
    logits_q = output_quant_range(INT8_ONNX, z_fp32)
    results["quality"] = {"fp32": q_fp32, "int8": q_int8, "se_single_model": se_single,
                          "max_abs_logit_diff_int8_vs_fp32": float(d.max()),
                          "mean_abs_logit_diff_int8_vs_fp32": float(d.mean()),
                          "logits_quantization": logits_q}

    # П. 4
    results["per_tensor"] = {"ranges": print_ranges(channel_ranges(FP32_ONNX)),
                             "prediction": PER_TENSOR_PREDICTION}
    print()
    print(PER_TENSOR_PREDICTION)
    quant_pt_s = quantize(xs_cal, INT8_PT_ONNX, per_channel=False)
    z_pt8 = onnx_logits(make_session(INT8_PT_ONNX), xs)
    q_pt8 = quality_row("INT8 per-tensor", z_pt8, z_fp32, ys)
    print("\nРезультат досліду (затримка не міряється):")
    print_quality([q_fp32, q_int8, q_pt8])
    print(verdict(q_pt8))
    d_pt = np.abs(z_pt8 - z_fp32)
    print(f"abs(z_INT8_per_tensor − z_FP32): макс. {d_pt.max():.4f}, середня {d_pt.mean():.4f}; "
          f"час quantize_static: {quant_pt_s:.2f} с; файл {INT8_PT_ONNX.stat().st_size / 1e6:.2f} МБ")
    results["per_tensor"].update({"quality": q_pt8, "quantize_static_s": quant_pt_s,
                                  "file_mb": INT8_PT_ONNX.stat().st_size / 1e6,
                                  "max_abs_logit_diff_vs_fp32": float(d_pt.max()),
                                  "mean_abs_logit_diff_vs_fp32": float(d_pt.mean())})

    # П. 5
    section("П. 5. Затримка (B = 1, 1 потік, 3 раунди × (20 прогрівальних + 100 вимірів))")
    x0 = np.ascontiguousarray(xs[:1])         # перше зображення test у порядку split.csv
    print(f"Вхід: {test_rows[0]['file']} ({test_rows[0]['label']}), {x0.dtype}, {tuple(x0.shape)}")
    sessions = {"FP32": make_session(FP32_ONNX), "INT8": make_session(INT8_ONNX)}
    times = measure_latency(sessions, x0)
    lat = summarize_latency(times, {"FP32": FP32_ONNX, "INT8": INT8_ONNX})
    ratios = print_latency(lat)
    results["latency"] = {"protocol": {"batch_size": 1, "intra_op_num_threads": 1,
                                       "inter_op_num_threads": 1, "rounds": ROUNDS,
                                       "warmup_per_round": WARMUP, "measured_per_round": MEASURED,
                                       "order_in_round": list(sessions), "input_file": test_rows[0]["file"]},
                          "variants": lat, **ratios}

    RESULTS_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗаписано {RESULTS_JSON.name}")


if __name__ == "__main__":
    main()
