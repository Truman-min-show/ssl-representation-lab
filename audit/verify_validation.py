"""Recompute validation.md tables from public evidence, without training or private files."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path.cwd()
EPS = 1e-6
DIM = 768
# classes, validation images per class, independent frozen-encoder audit
DATA = {"cf": (100, 60, "cf-raw.json"), "im": (1000, 10, "im04-raw.json")}
SOURCES = json.loads((ROOT / "config/sources.json").read_text(encoding="utf-8"))
PLAN = json.loads((ROOT / "packets.json").read_text(encoding="utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, where):
    if not condition:
        raise ValueError(f"请复核 {where}")


def close(x, y):
    # File consistency check only. Hypothesis decisions use their own tolerances.
    return math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-12)


def verdict(delta, tol=EPS):
    return "支持" if delta > tol else "反驳" if delta < -tol else "证据不足"


def pairs(ds):
    classes, each, _ = DATA[ds]
    n = classes * each
    same = n * (each - 1) // 2
    return same, n * (n - 1) // 2 - same


def calibration(c, where):
    d, n = c["d0"], c["n0"]
    ed, en = max(EPS, 2*d), max(EPS, 2*n)
    check(0 <= d <= 2 and 0 <= n < math.inf and
          c.get("eps_d", c.get("epsilon_D")) == ed and
          c.get("eps_n", c.get("epsilon_N")) == en, where)
    return d, n, ed, en


def frozen():
    ref = {}
    values = ["| 运行 ID | U | 类内余弦距离 | 类间余弦距离 | R |",
              "|---|---:|---:|---:|---:|"]
    decisions = ["| 数据集与证据 | 同类对 | 异类对 | H1a · ΔU | H1b · ΔR |",
                 "|---|---:|---:|---:|---:|"]
    for ds, (classes, each, filename) in DATA.items():
        record = read(ROOT / "audit" / filename)
        check(record["n_val"] == classes * each and
              record["split_sha256"] == SOURCES[ds]["split_sha256"], filename)
        for source in ("simclr", "mae"):
            packet = f"{ds}_{source}"
            m = record[source]
            if ds == "cf":
                check(record["weights"][source] == SOURCES[source]["sha256"], packet)
                counts, c = m["pairs_intra_inter"], m["calibration"]
            else:
                counts = record["n_intra"], record["n_inter"]
                c = record[packet + "_calibration"]
            check(tuple(counts) == pairs(ds), packet)
            calibration(c, packet)
            a, b, u = m["intra_cos"], m["inter_cos"], m["uniformity"]
            check(0 <= a <= 2 and 0 < b <= 2 and -8 <= u <= 0 and close(a/b, m["ratio_cos"]), packet)
            ref[packet] = u, a/b
            values.append(f"| {packet}_raw | {u:.6f} | {a:.6f} | {b:.6f} | {a/b:.6f} |")
        delta = [a-b for a, b in zip(ref[ds+"_mae"], ref[ds+"_simclr"])]
        for key, diff in zip(("uniformity", "ratio_cos"), delta):
            check(close(record["mae_minus_simclr"][key], diff), filename)
        same, other = pairs(ds)
        decisions.append(f"| [{ds}]({filename}) | {same:,} | {other:,} | " +
                         " | ".join(f"{d:+.6f}，{verdict(d)}" for d in delta) + " |")
    return ref, values + [""] + decisions


def spectrum(path, expected, nrows):
    # analysis.spectrum uses reduced SVD on a sample-by-D or class-by-D matrix.
    entries = rows(path)
    s = [float(r["singular_value"]) for r in entries]
    check(len(s) == min(nrows, DIM) and s == sorted(s, reverse=True) and
          math.isfinite(s[0]) and s[0] > 0 and s[-1] >= 0, path)
    total = math.fsum(v*v for v in s)
    cumulative = 0
    for k, (entry, v) in enumerate(zip(entries, s), 1):
        energy = v*v/total
        cumulative += energy
        check(int(entry["k"]) == k and close(float(entry["energy"]), energy) and
              close(float(entry["cumulative_energy"]), cumulative), path)
        if k in expected:
            check(close(cumulative, expected[k]), path)


def verify_run(folder, row, doc, ds, source):
    rid, m = row["id"], row["metrics"]
    method = rid.rsplit("_", 1)[1]
    run = folder / rid
    meta = read(run / "run.json")
    classes, each, _ = DATA[ds]
    check(all((run / name).is_file() for name in ("tsne.png", "umap.png")), rid)
    check(meta["id"] == rid and meta["synthetic"] is False and meta["seed"] == 42 and
          meta["mode"] == doc["mode"] and meta["operator"] == doc["operator"] and
          meta["n_val"] == row["n_val"] == classes*each, rid)
    stats = rows(run / "stats.csv")
    s = {r["metric"]: float(r["value"]) for r in stats}
    check(len(s) == len(stats) and (s["intra_pairs"], s["inter_pairs"]) == pairs(ds)
          and all(math.isfinite(v) for v in s.values()) and s["norm_mean"] > 0 and
          s["inter_cos"] > 0, rid)
    check(sum(v is not None for v in m.values()) == {"raw": 9, "lp": 15, "r8": 14, "r16": 14}[method], rid)
    for k, v in m.items():
        check(k not in s if v is None else close(v, s[k]), f"{rid}/{k}")
    spectrum(run / "spectrum.csv", {10: m["feat_e10"], 50: m["feat_e50"]}, row["n_val"])
    if method == "lp":
        spectrum(run / "head_spectrum.csv", {10: m["head_e10"]}, classes)
    rank = int(method[1:]) if method in ("r8", "r16") else 0
    lora = meta["lora"]
    if rank:
        check(lora["rank"] == lora["alpha"] == rank and lora["scale"] == 1 and
              lora["dropout"] == 0, rid)
    else:
        check(lora is None, rid)
    if doc["mode"] == "independent":  # 04, separate Q and V adapters
        check(meta["source_fingerprint"] == doc["original_fingerprint"] and
              meta["model"]["sha256"] == SOURCES[source]["sha256"] and
              meta["dataset"]["index_csv_sha256"] == doc["dataset"]["index_csv_sha256"] and
              meta["validation"] == m and meta["eval_precision"] == "fp32" and
              meta["adapter_params"] == 12*4*768*rank, rid)
        if rank:
            check(lora["targets"] == ["q", "v"] and lora["independent"] and
                  lora["blocks"] == list(range(12)) and meta["precision"] == "fp16_amp", rid)
        elif method == "lp":
            check(set(meta["updated"]) == {"classifier.weight", "classifier.bias"}, rid)
    else:
        check(meta.get("code_version", meta.get("release_commit")) == doc["code_version"] and
              meta.get("manifest_sha256", meta.get("lock_sha256")) == doc["manifest_sha256"] and
              meta["precision"] == "fp32" and meta["feature_dim"] == DIM and
              meta["n_classes"] == classes and
              meta["parameters"]["head_trainable"] == (0 if method == "raw" else (DIM+1)*classes) and
              meta["parameters"]["backbone_trainable"] == 12*4*DIM*rank, rid)
        if rank:
            check(lora["layers"] == 12 and lora["target"] == "attn.qkv", rid)
        if method != "raw":
            check(meta["reference"] == doc["packet"]+"_raw" and
                  close(meta["validation_top1"], m["top1"]), rid)
    if method == "raw":
        check(meta["epochs"] == 0 and m["top1"] is None, rid)
        return m, meta, "—"
    curve = rows(run / "curve.csv")
    check(meta["selection"] == "last" and len(curve) == meta["epochs"] == (20 if rank else 30)
          and meta["batch_size"] == 128 and meta["lr"] == (0.0005 if rank else 0.001)
          and all(int(r["epoch"]) == i and 0 <= float(r["val_top1"]) <= 1
                  for i, r in enumerate(curve, 1))
          and close(float(curve[-1]["val_top1"]), m["top1"])
          and -1 <= m["paired_cos"] <= 1 and 0 <= m["overlap10"] <= 1, rid)
    peak = max(curve, key=lambda r: float(r["val_top1"]))
    return m, meta, f"{float(peak['val_top1']):.2%}（第 {peak['epoch']} 轮）"


def packet_rows(folder, packet):
    doc = read(folder / "summary.json")
    ds, source = packet.split("_")
    owner = PLAN[packet]["owner"]
    check(doc["packet"] == packet and doc.get("owner", owner) == owner and
          [r["id"] for r in doc["runs"]] == PLAN[packet]["runs"], packet)
    if packet == "im_simclr":
        check(doc["mode"] == "independent" and doc["operator"] == "04" and
              doc["metrics_split"] == "val" and
              doc["dataset"]["split_sha256"] == SOURCES[ds]["split_sha256"] and
              doc["model"]["sha256"] == SOURCES[source]["sha256"], packet)
    else:
        manifest = doc["manifest"]
        content = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(content).hexdigest()
        doc.setdefault("manifest_sha256", digest)  # Original trial stores this hash only per run.
        check(doc["mode"] == manifest["mode"] == "trial" and doc["operator"] == "01" and
              manifest["packet"] == packet and doc["manifest_sha256"] == digest and
              manifest["datasets"][ds]["n_val"] == DATA[ds][0] * DATA[ds][1] and
              manifest["datasets"][ds]["split_sha256"] == SOURCES[ds]["split_sha256"] and
              manifest["weights"][source] == SOURCES[source]["sha256"], packet)
    # Published 06 layout and the nested layout from trial's review directory.
    evidence = folder / "evidence" / packet
    if not evidence.is_dir():
        evidence = folder
    runs = [verify_run(evidence, row, doc, ds, source) for row in doc["runs"]]
    return runs, doc["operator"], evidence.relative_to(ROOT).as_posix()


def paired(ref):
    pending = []
    limits = ["| 包与证据 | 主责 / 执行 | d₀ / n₀ | εD / εN | raw 相对复核的 ΔU / ΔR |",
              "|---|---|---:|---:|---:|"]
    decisions = ["| 包 | H2 · D(lp) / 范数相对误差 | H3 · r8 − LP | H3 · r16 − LP | H4 · r16 − r8 |",
                 "|---|---:|---:|---:|---:|"]
    detail = ["### 末轮分类与几何旁证", "",
              "链接指向各运行的配置、曲线、能量谱和投影图。重叠度与能量均用比例，峰值为逐轮验证 Top-1 的最大值。横线表示指标不适用。",
              "", "| 运行 ID | D | 平均范数 | 前 10 维重叠度 | 前 10 维能量 | 前 50 维能量 | Alignment | 末轮 Top-1 | 验证峰值 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for packet, (u, ratio) in ref.items():
        owner = PLAN[packet]["owner"]
        rel = f"contributions/{owner}"
        folder = ROOT / rel
        if not (folder / "summary.json").exists():
            pending.append(f"{owner}（{packet}）")
            operator = "01" if packet.startswith("cf_") else "待核"
            if packet in ("cf_simclr", "cf_mae"):
                early = read(ROOT / "audit/cf-lp.json")
                probe = early[packet+"_lp"]
                d, n, ed, en = calibration(probe["calibration"], packet)
                check(early["split_sha256"] == SOURCES["cf"]["split_sha256"] and
                      early["operator"] == operator and early["mode"] == "trial" and
                      early["n_val"] == early["n_test"] == 6000 and probe["epochs"] == 30 and
                      probe["identical_to_raw"] and probe["lp_check"] == {
                          "within_tolerance": True, "drift": 0, "relative_norm": 0}, packet)
                for split in ("validation","test"):
                    scores = probe[split]
                    check(set(scores) == {"top1", "auc", "f1"} and
                          all(0 <= x <= 1 for x in scores.values()) and
                          close(scores["top1"]*6000, round(scores["top1"]*6000)), packet)
                limits.append(f"| [{packet}](cf-lp.json) | {owner} / {operator} | "
                              f"{d:.3g} / {n:.3g} | {ed:g} / {en:g} | LP 已复核，待整包 |")
                decisions.append(f"| {packet} | 0 / 0，支持 |" + " 证据不足 |"*3)
                continue
            limits.append(f"| {packet} | {owner} / {operator} | 待交 | 待交 | 仅有冻结复核 |")
            decisions.append(f"| {packet} |" + " 证据不足 |"*4)
            continue
        runs, operator, evidence = packet_rows(folder, packet)
        (raw, base, _), (lp, probe, _), (_, low, _), (_, high, _) = runs
        d, n, ed, en = calibration(base["calibration"], packet)
        du, dr = raw["uniformity"]-u, raw["intra_cos"]/raw["inter_cos"]-ratio
        limits.append(f"| [{packet}](../{rel}/summary.json) | {owner} / {operator} | "
                      f"{d:.3g} / {n:.3g} | {ed:g} / {en:g} | {du:+.3g} / {dr:+.3g} |")
        for k in ("lr", "epochs", "optimizer", "batch_size", "micro_batch", "precision", "weight_decay"):
            check(low[k] == high[k], f"{packet}/{k}")
        dl, d8, d16 = [1 - m["paired_cos"] for m, _, _ in runs[1:]]
        rel_n = abs(lp["norm_mean"]/raw["norm_mean"] - 1)
        stable = dl <= ed and rel_n <= en
        if probe["mode"] == "trial":
            test = probe["lp_check"]
            check(close(test["drift"], dl) and close(test["relative_norm"], rel_n)
                  and test["within_tolerance"] == stable, packet)
        h2 = "支持" if stable else "证据不足，需复测"
        h3 = [f"{x:+.6f}，{verdict(x, ed)}" if stable else "证据不足" for x in (d8-dl, d16-dl)]
        decisions.append(f"| {packet} | {dl:.6g} / {rel_n:.6g}，{h2} | {h3[0]} | {h3[1]} | "
                         f"{d16-d8:+.6f}，{verdict(d16-d8, ed)} |")
        for rid, (m, _, peak) in zip(PLAN[packet]["runs"], runs):
            drift = "—" if m["paired_cos"] is None else f"{1-m['paired_cos']:.6f}"
            overlap = "—" if m["overlap10"] is None else f"{m['overlap10']:.6f}"
            top = "—" if m["top1"] is None else f"{m['top1']:.2%}"
            detail.append(f"| [{rid}](../{evidence}/{rid}/) | {drift} | {m['norm_mean']:.4f} | "
                          f"{overlap} | {m['feat_e10']:.6f} | {m['feat_e50']:.6f} | "
                          f"{m['alignment']:.6f} | {top} | {peak} |")
    if pending:
        scope = "阶段复核 · 两个数据集的 H1 均已判定。尚待收齐 " + "、".join(pending) + "的 LoRA 证据。"
    else:
        scope = "两套数据的四个预训练包均已纳入。随机初始化基线不参与假设判定。"
    note = "上表末列是包内 raw 减去 H1 冻结复核的数值，用于检查来源差异。"
    return [scope], limits + ["", note, ""] + decisions + [""] + detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh validation.md tables")
    args = parser.parse_args()
    path = Path(__file__).with_name("validation.md")
    original = text = path.read_text(encoding="utf-8")
    ref, first = frozen()
    scope, second = paired(ref)
    for tag, lines in (("scope", scope), ("raw", first), ("paired", second)):
        start, end = f"<!-- {tag} -->", f"<!-- /{tag} -->"
        check(text.count(start) == text.count(end) == 1 and text.index(start) < text.index(end), tag)
        text = text.split(start)[0] + start + "\n\n" + "\n".join(lines) + "\n\n" + end + text.split(end)[1]
    if args.write:
        path.write_text(text, encoding="utf-8", newline="\n")
    check(args.write or original == text, "validation.md 与实测汇总不一致，确认新证据后用 --write 更新")
    print("H1–H4 公开表格核验通过。正文、私有预测和原始归档需另行复核。")


if __name__ == "__main__":
    main()
