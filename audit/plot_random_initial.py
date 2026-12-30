"""Plot the pre-training random baseline from one existing local run, on CPU."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import analysis


LAYOUT = {"cf_random": (100, 60, 20), "im_random": (1000, 10, 2)}
ARTIFACTS = ("run.json", "validation.npz", "initial.npz")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locate(run_id, private, run_dir):
    if run_dir:
        return run_dir
    options = [p for p in (private / "runs").glob("*/random/" + run_id)
               if (p / "complete.json").is_file()]
    check(len(options) == 1, "需且仅需一份已完成的归档。可用 --run-dir 指定单个运行目录。")
    return options[0]


def inputs(folder, run_id):
    """Read only the fixed files used here. Never follow filenames from the manifest."""
    check(folder.name == run_id, "运行目录名与请求的 ID 不一致")
    for name in ("complete.json", *ARTIFACTS):
        p = folder / name
        check(p.is_file() and not p.is_symlink(), "缺少普通文件 " + name)
    receipt = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    for name in ARTIFACTS:
        check(digest(folder / name) == receipt["files"][name], "归档摘要不符 " + name)
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    check(meta["id"] == run_id and meta["mode"] in ("trial", "run"), "运行编号或模式不符")
    check(meta["synthetic"] is False, "合成测试不能作为实验材料")
    check(re.fullmatch(r"0[1-9]|1[01]", meta["operator"]), "执行者编号无效")
    classes, per_class, per_plot = LAYOUT[run_id]
    count = classes * per_class
    check((meta["n_val"], meta["feature_dim"], meta["n_classes"],
           meta["plot_per_class"], meta["seed"]) == (count, 768, classes, per_plot, 42),
          "样本数、特征维数、类别数、选样配额或种子与实验设置不符")
    val = analysis.read_npz(folder / "validation.npz")
    original = analysis.read_npz(folder / "initial.npz")
    ids = analysis.ids(val["ids"])
    labels = val["labels"]
    check(labels.shape == (count,) and labels.dtype.kind in "iu" and len(ids) == count,
          "验证 ID 或标签数量不符")
    check(np.array_equal(np.sort(labels), np.repeat(np.arange(classes), per_class)),
          "验证类别配额不符")
    check(np.array_equal(analysis.align(ids, original["ids"], original["labels"]), labels),
          "训练前标签与验证集不一致")
    x = analysis.align(ids, original["ids"], analysis.matrix(original["features"]))
    check(x.shape == (count, 768), "训练前特征形状不符")
    selected = analysis.ids(val["plot_ids"])
    # Match training.inputs.plot_ids without importing the training stack.
    def order(sid):
        return hashlib.sha256(f"plot/42/{sid}".encode()).hexdigest(), sid

    groups = [[] for _ in range(classes)]
    for sid, label in zip(ids, labels):
        groups[label].append(sid)
    expected = sorted(sid for g in groups for sid in sorted(g, key=order)[:per_plot])
    check(np.array_equal(selected, expected), "归档的绘图样本与固定抽样不符")
    index = {sid: i for i, sid in enumerate(ids)}
    ix = [index[sid] for sid in selected]
    config = {k: meta["analysis"][k] for k in
              ("tsne_perplexity", "umap_neighbors", "umap_min_dist")}
    config["seed"] = meta["seed"]
    return x[ix], labels[ix], config, meta["operator"]


def render(folder, run_id, data):
    from PIL import Image
    from plots.visualize import embedding_plots

    x, y, config, _ = data
    parent = Path("private/random-initial")
    dest = parent / (run_id + "-" + digest(folder / "complete.json")[:16])
    check(not dest.exists(), "同一归档的绘图目录已存在，保留原图")
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as temp:
        staging = Path(temp) / "figures"
        staging.mkdir()
        embedding_plots(x, y, staging, config)
        check({p.name for p in staging.iterdir()} == {"tsne.png", "umap.png"}, "意外的绘图输出")
        for png in staging.iterdir():
            check(0 < png.stat().st_size <= 5 * 1024**2, "图像大小不符合提交约定")
            with Image.open(png) as im:
                check(im.format == "PNG" and set(im.info) <= {"Software", "dpi"},
                      "PNG 附加信息需另行核验")
                check(im.info.get("Software", "").startswith("Matplotlib") or
                      "Software" not in im.info, "绘图软件元数据异常")
                im.verify()
        staging.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", choices=LAYOUT)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--private", type=Path, default=Path("private"))
    source.add_argument("--run-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    folder = locate(args.run_id, args.private, args.run_dir)
    data = inputs(folder, args.run_id)
    print(f"{args.run_id}，原运行执行者 {data[3]}，训练前验证特征，绘图样本 {len(data[0])} 张。")
    if not args.check_only:
        print(f"本地绘图目录 {render(folder, args.run_id, data).as_posix()}")


if __name__ == "__main__":
    # Limit optional imports used by the plotting libraries to the CPU.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    main()
