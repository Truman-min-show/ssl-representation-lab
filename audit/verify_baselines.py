"""Validate the two independent supervised baselines using only public evidence."""
import hashlib
import json
import math

from verify_validation import (DATA, PLAN, ROOT, SOURCES, check, close, pairs, read, rows, spectrum)

GEOMETRY = set("norm_mean intra_l2 inter_l2 intra_cos inter_cos uniformity feat_e10 feat_e50".split())
SCORES = ("top1", "f1", "auc")
FIGURES = ("tsne.png", "umap.png")
OWNER = PLAN["random"]["owner"]
ROOT10 = ROOT / "contributions" / OWNER


def verify_geometry(base, values, ds, first):
    classes, per_class, _ = DATA[ds]
    fields = GEOMETRY if first else GEOMETRY.union(SCORES, {"alignment"})
    check({k for k, v in values.items() if v is not None} == fields and
          all(math.isfinite(values[k]) for k in fields), base)
    stats = rows(base / "stats.csv")
    data = {r["metric"]: float(r["value"]) for r in stats}
    allowed = fields | {"intra_pairs", "inter_pairs"}
    if not first:
        allowed.add("norm_std")
        check(0 <= data["norm_std"] < math.inf, base)
    check(len(stats) == len(data) and set(data) == allowed and
          (data["intra_pairs"], data["inter_pairs"]) == pairs(ds) and
          all(close(data[k], values[k]) for k in fields), base)
    check(0 <= data["feat_e10"] <= data["feat_e50"] <= 1 and
          -8 <= data["uniformity"] <= 0 and 0 <= data["intra_cos"] <= 2 and
          0 < data["inter_cos"] <= 2 and data["norm_mean"] > 0 and
          data["intra_l2"] >= 0 and data["inter_l2"] > 0, base)
    if not first:
        check(0 <= data["alignment"] <= 4 and
              all(values[k] is None for k in ("paired_cos", "overlap10", "head_e10")), base)
    spectrum(base / "spectrum.csv", {10: data["feat_e10"], 50: data["feat_e50"]},
             classes * per_class)
    for name in FIGURES:
        f = base / name
        check(f.is_file() and not f.is_symlink() and 0 < f.stat().st_size <= 5*1024**2 and
              f.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f)
    return data


def verify_row(record, doc):
    rid = record["id"]
    base = ROOT10 / rid
    ds = rid[:2]
    classes, each, _ = DATA[ds]
    n = classes * each
    check(record["n_val"] == n, rid)
    run = read(base / "run.json")
    check(run["id"] == rid and run["mode"] == doc["mode"] and
          run["manifest_sha256"] == doc["manifest_sha256"] and
          run["code_version"] == record["code_version"] and
          record["code_version"] in (doc["source_commit"], "archive-"+doc["manifest"]["release_sha256"])
          and run["synthetic"] is False and run["operator"] == doc["operator"], rid)
    check(run["n_val"] == run["n_test"] == n and run["n_classes"] == classes and
          run["seed"] == 42 and run["feature_dim"] == 768 and run["plot_per_class"]*classes == 2000 and
          run["parameters"] == dict(backbone_frozen=0, backbone_trainable=85798656,
                                    head_trainable=769*classes) and run["lora"] is None and
          run["selection"] == "last" and run["optimizer"] == "AdamW" and
          run["lr"] == 0.0003 and run["precision"] == "fp32" and run["weight_decay"] == 0.01 and
          run["epochs"] == 30 and run["batch_size"] == 128 and run["micro_batch"] == 8, rid)
    required = {"run.json", "curve.csv"} | {prefix+name for prefix in ("", "initial/")
                                         for name in ("stats.csv", "spectrum.csv", *FIGURES)}
    check(sorted(record["evidence"]) == sorted(rid+"/"+name for name in required), rid)
    verify_geometry(base / "initial", record["initial"], ds, True)
    metrics = verify_geometry(base, record["metrics"], ds, False)
    table = rows(base / "curve.csv")
    check([int(row["epoch"]) for row in table] == list(range(1, 31)), rid)
    for row in table:
        for key, size in (("train_top1", 8*n), ("val_top1", n)):
            value = float(row[key])
            check(0 <= value <= 1 and abs(value*size-round(value*size)) < 1e-7, rid)
    check(close(float(table[-1]["train_top1"]), run["last_train_top1"]) and
          close(float(table[-1]["val_top1"]), metrics["top1"]) and
          close(metrics["top1"], run["validation_top1"]), rid)
    for scores in (metrics, run["final_test"]):
        check(all(0 <= scores[k] <= 1 for k in SCORES) and
              abs(scores["top1"]*n-round(scores["top1"]*n)) < 1e-7, rid)
    return record, run, base


def baselines():
    doc = read(ROOT10 / "summary.json")
    manifest = doc["manifest"]
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    check(doc["manifest_sha256"] == digest.hexdigest() and
          doc["packet"] == manifest["packet"] == "random" and manifest["weights"] == {} and
          doc["mode"] == manifest["mode"] == "trial" and manifest["seed"] == 42 and
          doc["owner"] == OWNER and doc["operator"] == "01" and
          doc["config"] == read(ROOT / "config/experiment.json") and
          doc["source_commit"] == "770b6f39f6352ea1118c7901088764db3b5e1572" and
          [rec["id"] for rec in doc["runs"]] == PLAN["random"]["runs"], "random")
    for ds, (n, each, _) in DATA.items():
        check(manifest["datasets"][ds] == {"split_sha256": SOURCES[ds]["split_sha256"],
                                          "n_val": n*each}, ds)
    lock = read(ROOT / "lock.json")
    check(all(manifest[key] == lock[key] for key in ("formula_sha256", "release_sha256")),
          "random code")
    return doc["source_commit"], [verify_row(rec, doc) for rec in doc["runs"]]


if __name__ == "__main__":
    for row, meta, _ in baselines()[1]:
        print(row["id"], "30 epochs", "val", f"{meta['validation_top1']:.2%}",
              "test", f"{meta['final_test']['top1']:.2%}")
