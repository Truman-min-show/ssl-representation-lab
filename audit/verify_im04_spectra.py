"""01 补充复核。只读 04、06 公开文件，核对完整谱、几何统计与末轮曲线。"""

import csv
import json
import math
import sys
from pathlib import Path


def require(condition, context):
    if not condition:
        raise ValueError(context)


def close(a, b, context):
    require(math.isfinite(a) and math.isclose(a, b, rel_tol=0, abs_tol=1e-10), context)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check_spectrum(path, metrics, head=False, classes=1000):
    table = rows(path)
    count = min(768, classes) if head else 768
    require([int(r["k"]) for r in table] == list(range(1, count+1)), path)
    values = [float(r["singular_value"]) for r in table]
    require(all(math.isfinite(x) and x >= 0 for x in values), path)
    require(all(a >= b for a, b in zip(values, values[1:])), path)
    # 经济型 SVD 的分类头谱长度取类别数与特征维数中的较小值。
    require(values[9] > sys.float_info.epsilon * 768 * values[0], path)
    require(values[9] - values[10] > 1e-12 * values[0] + 1e-9 * values[10], path)
    total = math.fsum(v * v for v in values)
    energy = [v * v / total for v in values]
    cum = [math.fsum(energy[:k]) for k in range(1, len(values) + 1)]
    prev = 0.0
    for row, part, running in zip(table, energy, cum):
        close(float(row["energy"]), part, path)
        saved = float(row["cumulative_energy"])
        require(saved >= prev, path)
        close(saved, running, path)
        prev = saved
    close(prev, 1.0, path)
    close(cum[9], metrics["head_e10" if head else "feat_e10"], path)
    if not head:
        close(cum[49], metrics["feat_e50"], path)
    k90 = next(k for k, f in enumerate(cum, 1) if f >= 0.90)
    return dict(s=values, energy=energy, cum=cum, total=total, k90=k90)


def read_runs(root):
    data = {}
    for owner, model, operator in [("04", "simclr", "04"), ("06", "mae", "01")]:
        folder = root / "contributions" / owner
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        require(summary["operator"] == operator and summary["owner"] == owner, folder)
        runs = {row["id"]: row for row in summary["runs"]}
        require(len(runs) == len(summary["runs"]) == 4, folder)
        for method in ("raw", "lp", "r8", "r16"):
            name = f"im_{model}_{method}"
            row = runs[name]
            base = folder / name
            run = json.loads((base / "run.json").read_text(encoding="utf-8"))
            require(run["id"] == name and run["operator"] == operator, name)
            require(row["n_val"] == run["n_val"] == 10000 and run["seed"] == 42, name)
            stats = {r["metric"]: float(r["value"]) for r in rows(base / "stats.csv")}
            for key, value in row["metrics"].items():
                if value is not None:
                    close(stats[key], value, f"{name} / {key}")
            require(stats["intra_pairs"] == 45000 and stats["inter_pairs"] == 49950000, name)
            spec = check_spectrum(base / "spectrum.csv", stats)
            item = dict(stats=stats, spec=spec)
            if method == "lp":
                item["head"] = check_spectrum(base / "head_spectrum.csv", stats, head=True)
                require(spec["s"] == data[(model, "raw")]["spec"]["s"], name)
            if method != "raw":
                require(0 <= stats["overlap10"] <= 1 and -1 <= stats["paired_cos"] <= 1, name)
                curve = rows(base / "curve.csv")
                epochs = 30 if method == "lp" else 20
                require(run["epochs"] == epochs and run["selection"] == "last", name)
                require([int(r["epoch"]) for r in curve] == list(range(1, epochs + 1)), name)
                for key in ("train_top1", "val_top1"):
                    item[key] = [float(r[key]) for r in curve]
                    require(all(0 <= v <= 1 for v in item[key]), name)
                close(item["val_top1"][-1], stats["top1"], name)
                item["test"] = run["test" if owner == "04" else "final_test"]["top1"]
                require(0 <= item["test"] <= 1, name)
                if owner == "04":
                    close(item["test"], row["test"]["top1"], name)
            data[model, method] = item
    return data


if __name__ == "__main__":
    records = read_runs(Path(__file__).resolve().parents[1])
    print("matrix        sum_squares       E1      E10      E50  k90    sigma10    sigma11")
    for (model, method), item in records.items():
        for key in ("spec", "head"):
            if key in item:
                spec = item[key]
                name = model + "_" + (method if key == "spec" else key)
                e = spec["cum"]
                s = spec["s"]
                print(f"{name:12} {spec['total']:13.3f} {e[0]:8.4%} {e[9]:8.4%} "
                      f"{e[49]:8.4%} {spec['k90']:4d} {s[9]:10.5f} {s[10]:10.5f}")
    print("8 public runs, 10 spectra and 6 final validation results verified.")
