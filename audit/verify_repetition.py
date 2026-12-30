"""Check the two same-seed ImageNet-mini runs from public records, without training."""
import math

if __package__:
    from .verify_validation import PLAN, ROOT, SOURCES, check, close, pairs, read, rows, spectrum
else:
    from verify_validation import PLAN, ROOT, SOURCES, check, close, pairs, read, rows, spectrum

BASE = ROOT / "contributions/10"
RID = "im_random"
SCORES = ("top1", "auc", "f1")
GEOMETRY = ("norm_mean", "intra_cos", "inter_cos", "intra_l2", "inter_l2", "uniformity")


def accuracy(x, n):
    return 0 <= x <= 1 and abs(x * n - round(x * n)) < 1e-7


def measure(folder, run, record, initial):
    n = run["n_val"]
    check(run["id"] == record["id"] == RID and run["synthetic"] is False and
          n == record["n_val"] == run["n_test"] == 10000, folder)
    curve = rows(folder / "curve.csv")
    check([int(r["epoch"]) for r in curve] == list(range(1, 31)) and
          all(set(r) == {"epoch", "train_top1", "val_top1"} for r in curve), folder)
    train = [float(r["train_top1"]) for r in curve]
    val = [float(r["val_top1"]) for r in curve]
    check(all(accuracy(x, 80000) for x in train) and all(accuracy(x, n) for x in val)
          and close(train[-1], run["last_train_top1"]) and close(val[-1], run["validation_top1"]), folder)
    m, test = record["metrics"], run["final_test"]
    check(close(val[-1], m["top1"]) and accuracy(test["top1"], n)
          and all(0 <= scores[k] <= 1 for scores in (m, test) for k in SCORES), folder)
    table = rows(folder / "stats.csv")
    stats = {r["metric"]: float(r["value"]) for r in table}
    fields = GEOMETRY + SCORES + ("feat_e10", "feat_e50", "alignment")
    check(len(table) == len(stats) and all(close(m[k], stats[k]) for k in fields) and
          all(m[k] is None for k in ("paired_cos", "head_e10", "overlap10")) and
          (stats["intra_pairs"], stats["inter_pairs"]) == pairs("im") and
          0 <= m["alignment"] <= 4 and 0 <= stats["norm_std"] < math.inf, folder)
    for g in (initial, m):
        check(all(math.isfinite(g[k]) for k in GEOMETRY) and g["norm_mean"] > 0 and
              0 <= g["intra_cos"] <= 2 and 0 < g["inter_cos"] <= 2 and
              g["intra_l2"] >= 0 and g["inter_l2"] > 0 and -8 <= g["uniformity"] <= 0, folder)
    path = folder / "spectrum.csv"
    spectrum(path, {10: m["feat_e10"], 50: m["feat_e50"]}, n)
    k90 = next(int(r["k"]) for r in rows(path) if float(r["cumulative_energy"]) >= 0.9)
    return dict(train=train, val=val, test=test["top1"], peak_epoch=val.index(max(val)) + 1,
                k90=k90, metrics=m, initial=initial, ratio_cos=m["intra_cos"] / m["inter_cos"],
                initial_ratio_cos=initial["intra_cos"] / initial["inter_cos"])


def verify():
    """Return the original and repeated run, in this order. Run from the project root."""
    main, extra = BASE / RID, BASE / "im_random_operator10"
    source, repeat = read(BASE / "summary.json"), read(extra / "result.json")
    a, b = read(main / "run.json"), read(extra / "run.json")
    cfg = read(ROOT / "config/experiment.json")
    check(source["config"] == repeat["config"] == cfg and cfg["random"]["epochs"] == 30 and
          cfg["seed"] == 42 and repeat["delivery_scope"] == [RID] and
          repeat["mode"] == "independent" and
          source["operator"] == a["operator"] == "01" and repeat["operator"] == b["operator"] == "10"
          and a["code_version"] == source["source_commit"] and b["release_commit"] == repeat["code_version"]
          and a["resumed"] is False and b["resumed"] is True, "provenance")
    files = source["manifest"]["sources"]["im"]
    check(files == repeat["manifest"]["sources"]["im"] and
          all(files[k] == SOURCES["im"][k] for k in ("source", "revision", "split_sha256")), "input files")
    for doc in (source, repeat):
        mf = doc["manifest"]
        check(mf["datasets"]["im"] == {"n_val": 10000, "split_sha256": SOURCES["im"]["split_sha256"]}
              and mf["sources"]["im"]["split_sha256"] == SOURCES["im"]["split_sha256"]
              and mf["weights"] == {} and mf["seed"] == cfg["seed"] and mf["packet"] == "random"
              and mf["mode"] == "trial", "protocol")
    for key in ("seed", "batch_size", "micro_batch", "feature_dim", "eval_batch", "weight_decay", "analysis"):
        check(a[key] == b[key] == cfg[key], key)
    expected = dict(mode="trial", epochs=30, optimizer="AdamW", selection="last", lora=None,
                    precision="fp32", n_classes=1000, lr=cfg["random"]["lr"],
                    parameters=dict(backbone_frozen=0, backbone_trainable=85798656, head_trainable=769000))
    check(all(a[k] == b[k] == v for k, v in expected.items()) and
          repeat["selection"] == "epoch_30_last", "training settings")

    original, = (r for r in source["runs"] if r["id"] == RID)
    initial = {r["metric"]: float(r["value"]) for r in rows(main / "initial/stats.csv")}
    check(all(close(initial[k], original["initial"][k]) for k in GEOMETRY), "initial statistics")
    one = measure(main, a, original, original["initial"])
    two = measure(extra, b, repeat["run"], read(extra / "initial_stats.json"))
    test = read(extra / "test.json")
    check(test["n_test"] == b["n_test"] and
          all(close(test["metrics"][k], b["final_test"][k]) for k in SCORES), "held-out test")
    history = rows(extra / "training_summary.csv")
    check(len(history) == b["epochs"] and close(float(history[-1]["train_loss"]), b["last_train_loss"]),
          "training summary")
    for i, r in enumerate(history):
        check(int(r["epoch"]) == i + 1 and close(float(r["train_top1"]), two["train"][i]) and
              close(float(r["val_top1"]), two["val"][i]) and 0 <= float(r["train_loss"]) < math.inf,
              f"training summary, epoch {i + 1}")

    table = rows(ROOT / "audit/observed.csv")
    check(len(table) == 18 and {r["id"] for r in table} == {i for p in PLAN.values() for i in p["runs"]}
          and all(r["evidence"] != extra.relative_to(ROOT).as_posix() for r in table),
          "main table run IDs")
    row, = (r for r in table if r["id"] == RID)
    check(row["operator"] == a["operator"] and row["source"] == a["code_version"] and
          row["evidence"] == main.relative_to(ROOT).as_posix() and
          row["split_sha256"] == SOURCES["im"]["split_sha256"], "main table source")
    values = dict(peak_epoch=one["peak_epoch"], peak_val_top1=max(one["val"]), feat_k90=one["k90"],
                  final_train_top1=one["train"][-1], val_top1=one["val"][-1], test_top1=one["test"],
                  ratio_cos=one["ratio_cos"], uniformity=one["metrics"]["uniformity"])
    check(all(close(float(row[k]), v) for k, v in values.items()), "main table values")
    return one, two


if __name__ == "__main__":
    for label, r in zip(("original", "repeat"), verify()):
        print(f"{label}: train {r['train'][-1]:.4%}, val {r['val'][-1]:.2%}, test {r['test']:.2%}, "
              f"peak val {max(r['val']):.2%} at epoch {r['peak_epoch']}, "
              f"R {r['initial_ratio_cos']:.4f} -> {r['ratio_cos']:.4f}, "
              f"U {r['initial']['uniformity']:.4f} -> {r['metrics']['uniformity']:.4f}, "
              f"k90 {r['k90']}")
