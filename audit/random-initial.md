# 10 号随机基线的训练前投影

已有 `im_random` 或 `cf_random` 完整归档时，可用 CPU 画出**第一次参数更新之前**的 t-SNE 和 UMAP。训练结束后的投影继续沿用原结果。两张补图沿用原运行编号，不计新增实验。

在持有归档并获准使用的机器上，激活[项目 Python 环境](../docs/run.md)，进入仓库根目录。以下以 `im_random` 为例。处理另一组时将编号改为 `cf_random`。

```sh
python -m audit.plot_random_initial im_random --check-only
python -m audit.plot_random_initial im_random
```

脚本在 `private/runs/*/random/im_random/` 查找已完成的一次运行。若使用外置目录，在两条命令后追加与训练时相同的 `--private` 参数。若有多次运行，改用 `--run-dir` 指向其中一个以 `im_random` 或 `cf_random` 命名的原始运行目录。两种参数任选一种。仅有公开结果或 `review/` 时无法还原初始特征。

第一条命令按 [03 的归档格式](../training/runner.py)读取 `complete.json`，核对 `run.json`、`initial.npz`、`validation.npz` 的文件摘要、ID、标签、维数和固定选样。第二条命令复用 [09 的绘图函数](../plots/visualize.py)，按存档中的相同顺序选样。种子为 42，ImageNet-mini 每类 2 张，CIFAR-100 每类 20 张，各 2,000 张。两次降维独立拟合，不用跨图位移衡量漂移。脚本不读取原图、测试集、模型参数或预测，不启动训练，不修改原归档。

两张图保存在当前仓库的 `private/random-initial/` 下，命令会打印对应子目录。已存在的图不会被覆盖。需要交接时，人工检查后只选 `tsne.png` 和 `umap.png`，放入 `contributions/10/im_random/initial/` 或 `contributions/10/cf_random/initial/`。在 PR 标明原运行执行者、补图者及“训练前随机特征”。私人路径、样本 ID、特征和归档文件留在本地，不提交到 `inbox/` 或改写训练后证据。
