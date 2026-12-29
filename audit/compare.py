"""Compare the independent, public experiments. Never builds or changes a release packet."""
import argparse
import csv
import io
import math

from verify_validation import (DATA, PLAN, ROOT, SOURCES, calibration, check, close, frozen,
                               packet_rows, read, rows, verdict)
from verify_im04_spectra import check_spectrum
from verify_baselines import baselines

COLUMNS = (
    "id owner operator source mode split_sha256 config precision seed n_val epochs "
    "final_train_top1 peak_epoch peak_val_top1 val_top1 val_f1 val_auc n_test test_top1 "
    "test_f1 test_auc norm_mean intra_l2 inter_l2 intra_cos inter_cos ratio_cos alignment "
    "uniformity paired_cos drift overlap10 feat_e10 feat_e50 feat_k90 head_e10 head_e50 "
    "head_k90 evidence"
).split()
SCORES = ("top1", "f1", "auc")
DELTAS = ("drift", "val_top1", "test_top1", "val_f1", "val_auc", "overlap10", "feat_e10",
          "feat_e50", "ratio_cos", "alignment", "uniformity")
RANK_COLUMNS = (["packet", "r8", "r16", "eps_d", "h4"] + ["delta_" + k for k in DELTAS] +
                ["epochs_r8_ahead", "epochs_tied", "epochs_r16_ahead", "delta_val_last5"])


def check_scores(scores, n, where):
    check(all(math.isfinite(scores[k]) and 0 <= scores[k] <= 1 for k in SCORES) and
          abs(scores["top1"] * n - round(scores["top1"] * n)) < 1e-8, where)


def trained(row, record, run, base, plot):
    rid = row["id"]
    n = row["n_val"]
    curve = rows(base / "curve.csv")
    count = run["epochs"]
    check(run["selection"] == "last" and count == len(curve) and
          [int(x["epoch"]) for x in curve] == list(range(1, count + 1)), rid)
    scores = {k: [float(x[k]) for x in curve] for k in ("train_top1", "val_top1")}
    check(all(0 <= v <= 1 for seq in scores.values() for v in seq), rid)
    train, val = scores["train_top1"], scores["val_top1"]
    peak = max(range(count), key=val.__getitem__)  # first peak, never selected for testing
    metrics = record["metrics"]
    check(close(val[-1], metrics["top1"]), rid)
    if row["owner"] == "04":
        test = run["test"]
        check(record["n_test"] == run["split_counts"]["test"] == n and
              all(close(test[k], record["test"][k]) and close(metrics[k], run["validation"][k])
                  for k in SCORES), rid)
    else:
        test = run["final_test"]
        check(run["n_test"] == n and close(train[-1], run["last_train_top1"]), rid)
    for split, result in (("val", metrics), ("test", test)):
        check_scores(result, n, rid)
        for key in SCORES:
            row[split+"_"+key] = result[key]
    row.update(n_test=n, final_train_top1=train[-1], peak_val_top1=val[peak], peak_epoch=peak+1)
    if rid in ("cf_simclr_lp", "cf_mae_lp"):
        early = read(ROOT / "audit/cf-lp.json")
        check(early["split_sha256"] == row["split_sha256"] and
              early["source_commit"] == row["source"] and early["operator"] == row["operator"]
              and early[rid]["identical_to_raw"] and early[rid]["lp_check"] == run["lp_check"], rid)
        for split, result in (("validation", metrics), ("test", test)):
            check(all(close(result[k], early[rid][split][k]) for k in SCORES), rid)
    plot.update(scores, test=test["top1"])


def observed(packet, base, record, run, source, config):
    rid = record["id"]
    ds, method = rid[:2], rid.split("_")[-1]
    classes, per_class, _ = DATA[ds]
    m = record["metrics"]
    n = classes * per_class
    check(run["id"] == rid and run["n_val"] == n and run["synthetic"] is False, rid)
    row = dict(id=rid, owner=PLAN[packet]["owner"], operator=run["operator"],
               source=source, mode=run["mode"], split_sha256=SOURCES[ds]["split_sha256"],
               config=config, precision=run["precision"], seed=run["seed"], n_val=n,
               epochs=run["epochs"], evidence=base.relative_to(ROOT).as_posix())
    row.update({k: m[k] for k in ("norm_mean", "intra_l2", "inter_l2", "intra_cos", "inter_cos",
                                   "alignment", "uniformity", "feat_e10", "feat_e50")})
    check(0 <= m["intra_cos"] <= 2 and 0 < m["inter_cos"] <= 2 and
          m["intra_l2"] >= 0 and m["inter_l2"] >= 0 and m["norm_mean"] > 0 and
          -8 <= m["uniformity"] <= 0 and 0 <= m["alignment"] <= 4, rid)
    row["ratio_cos"] = m["intra_cos"]/m["inter_cos"]
    # Recompute the first 90% cutoff from unrounded singular values.
    plot = dict(spec=check_spectrum(base/"spectrum.csv", m), stats=m)
    row["feat_k90"] = plot["spec"]["k90"]
    if method == "lp":
        head = check_spectrum(base/"head_spectrum.csv", m, head=True, classes=classes)
        plot["head"] = head
        row.update(head_e10=m["head_e10"], head_e50=head["cum"][49], head_k90=head["k90"])
    if method != "raw":
        trained(row, record, run, base, plot)
        if method != "random":
            row.update(paired_cos=m["paired_cos"], drift=1-m["paired_cos"], overlap10=m["overlap10"])
    return row, plot


def compare(packet, folder):
    doc = read(folder/"summary.json")
    runs, operator, rel = packet_rows(folder, packet)
    _, model = packet.split("_")
    old = operator == "04"
    source = doc["original_fingerprint"] if old else doc["source_commit"]
    found, plots = {}, {}
    for record, (_, run, _) in zip(doc["runs"], runs, strict=True):
        rid = record["id"]
        method = rid.split("_")[-1]
        if old:
            check(run["source_fingerprint"] == source, rid)
        config = method
        if method in ("r8", "r16"):
            config += "-q-v" if old else "-qkv"
        found[method], plots[model, method] = observed(
            packet, ROOT/rel/rid, record, run, source, config)
    check(plots[model, "raw"]["spec"]["s"] == plots[model, "lp"]["spec"]["s"],
          packet + " raw/LP spectra")
    _, _, epsilon, _ = calibration(runs[0][1]["calibration"], packet)
    lo, hi = found["r8"], found["r16"]
    diff = {("delta_"+k): hi[k]-lo[k] for k in DELTAS}
    rank = dict(packet=packet, r8=lo["id"], r16=hi["id"], eps_d=epsilon,
                h4=verdict(diff["delta_drift"], epsilon), **diff)
    # 06's sensitivity analysis on the same validation set. No alternative model selection.
    n = lo["n_val"]
    changes = [(b-a)*n for a, b in zip(plots[model, "r8"]["val_top1"],
                                        plots[model, "r16"]["val_top1"], strict=True)]
    check(len(changes) == 20 and all(abs(x-round(x)) < 1e-8 for x in changes), packet)
    counts = [round(v) for v in changes]
    rank.update(epochs_r8_ahead=sum(v < 0 for v in counts),
                epochs_tied=counts.count(0), epochs_r16_ahead=sum(v > 0 for v in counts),
                delta_val_last5=sum(counts[-5:])/(5*n))
    return list(found.values()), rank, plots


def check_pairs(table, pairs):
    by_id = {r["id"]: r for r in table}
    expected = {rid[:-3] for rid in by_id if rid.endswith("_r8")}
    check(len(pairs) == len(expected) and {r["packet"] for r in pairs} == expected,
          "rank comparison coverage")
    for row in pairs:
        packet = row["packet"]
        c = {k: int(v) for k, v in row.items() if k != "packet"}
        classes, per_class, _ = DATA[packet[:2]]
        n = classes * per_class
        check(min(c.values()) >= 0 and c["n_test"] == n and
              c["both_wrong"] + c["both_correct"] + c["r8_only"] + c["r16_only"] == n and
              c["classes_r8"] + c["classes_r16"] + c["classes_tied"] == classes, packet)
        for m in ("r8", "r16"):
            correct = c["both_correct"] + c[m+"_only"]
            test = by_id[packet+"_"+m]
            check(test["n_test"] == n and close(test["test_top1"], correct/n) and
                  c["classes_"+m] <= c[m+"_only"], packet)
        # Counts are not recoverable from Top-1 alone. These are consistency bounds.
        net = c["r16_only"] - c["r8_only"]
        check(c["classes_r16"] - per_class*c["classes_r8"] <= net <=
              per_class*c["classes_r16"] - c["classes_r8"], packet)


def compilation():
    # Only consume a reviewed packet once. Separate raw audits feed H1, not extra runs.
    frozen()
    table, ranks, plots = [], [], {"cf": {}, "im": {}}
    for packet, info in PLAN.items():
        base = ROOT / "contributions" / info["owner"]
        if packet == "random":
            commit, evidence = baselines()
            for row, meta, path in evidence:
                result, _ = observed(packet, path, row, meta, commit, "random-full")
                table.append(result)
            continue
        results, rank, graph = compare(packet, base)
        table.extend(results)
        ranks.append(rank)
        plots[packet[:2]].update(graph)
    ids = [rid for p in PLAN.values() for rid in p["runs"]]
    check([x["id"] for x in table] == ids and len(set(ids)) == 18 and len(ranks) == 4,
          "packet plan and independent results")
    check_pairs(table, rows(ROOT / "audit/test-pairs.csv"))
    return table, ranks, plots


def formatted(columns, records):
    out = io.StringIO(newline="")
    csv_out = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    csv_out.writeheader()
    csv_out.writerows(records)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh two public CSV tables")
    args = parser.parse_args()
    table, ranks, _ = compilation()
    for filename, expected in [
            ("observed.csv", formatted(COLUMNS, table)),
            ("rank.csv", formatted(RANK_COLUMNS, ranks))]:
        path = ROOT / "audit" / filename
        if args.write:
            path.write_text(expected, encoding="utf-8", newline="\n")
        check(path.read_text(encoding="utf-8") == expected, path)
    print(f"{len(table)} results, {len(ranks)} rank comparisons. No training or release changes.")


if __name__ == "__main__":
    main()
