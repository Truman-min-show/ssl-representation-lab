# 09 · 统一指标、输入与绘图说明

依据主分支 `docs/protocol.md`、`docs/submit.md` 和 `packet.example.json`；代码接口供 03 整合。协议没有规定本地中间文件的具体格式，以下 NPZ/NPY 约定属于 **09 提议接口**，请 03 在正式冻结前确认，不改变公共 JSON 字段和指标公式。

## 1. 安装与调用

Python 3.11（或组内统一环境），依赖 NumPy、scikit-learn、matplotlib、umap-learn（后者依赖 numba 等）。推荐在独立环境执行 `python -m pip install numpy scikit-learn matplotlib umap-learn`；03 统一锁定版本后再训练。

根目录调用：

```python
from analysis import analyze
result = analyze(run_dir, reference_dir, config)
# result.keys() == {"metrics", "evidence", "retained"}
# 03 导出器另加 id、n_val，组装 runs；不要把结果直接当完整 packet。
```

也可执行：

```sh
python analysis.py --run-dir private/cf_mae_lp --reference-dir private/cf_mae_raw --config private/config.json
python -m unittest discover -s tests/09 -v
node check.mjs
```

raw、random 不传 reference_dir。LP、r8、r16 必须传同数据集同模型 raw 的运行目录。不要向 GitHub 提交以下 private 输入。

### 本地单次运行目录

| 文件 | 必含字段 / 形状 | 用途 |
| --- | --- | --- |
| features.npz | ids (N,), labels (N,) 整型, features (N,D) 浮点 | 整图 eval 的分类头前 CLS |
| view1.npz / view2.npz | 各自 ids (N,), features (N,D) | 同一图像的两个固定增强视图 |
| predictions.npz | ids (N,), probabilities (N,C), class_ids (C,) | 训练组真实验证概率；03 对 logits 做 softmax，列顺序由 class_ids 标明 |
| head.npy | (C,D) | 仅 LP 的线性头权重 W，不含 bias |
| run.json | id 与 run_id 一致，脱敏配置及日志摘要 | 03 提供，含耗时、峰值显存、复现命令 |
| curve.csv | epoch,train_top1,val_top1 | 03 提供，训练组必需，比例 0–1 |

每个文件的 ID 可乱序，程序统一为字符串按字典序排列；ID 不可重复、缺失或多出。任何配对标签不一致均报错。禁止自动取交集。参考组 run.json.id 应为同前缀的 raw。03 同时核验同一 lock、数据划分、权重和预处理；本模块仅检查 ID、形状、样本数及 reference 标识，不能证明来源真实。

### config 字段

```json
{
  "repo_root": ".",
  "packet": "cf_mae",
  "run_id": "cf_mae_lp",
  "retained": "cf_mae_lp-v1",
  "n_val": 6000,
  "feature_dim": 768,
  "seed": 42,
  "block_size": 512,
  "plot_ids": ["<已锁定的验证 ID 列表，实际需超过 30 个>"],
  "tsne_perplexity": 30,
  "umap_neighbors": 15,
  "umap_min_dist": 0.1
}
```

以上样本数与 ID 仅示意，不是已锁定值；按 lock.json 实际 n_val 填写。03 可额外传 `validation_ids`（全验证 ID，强烈建议）核验一致性；plot_ids 在同一数据集的所有组共享，排序与抽样方式由 03 冻结。不得把私有 ID 列表、配置或路径上传。

## 2. 指标（全部 15 个键与模板一致）

记 x_i 为原始 CLS，z_i=x_i/||x_i||₂，y_i 为标签，u_i、v_i 为两个增强后的单位向量。有 N 个验证样本，所有距离均为完整验证集。

| JSON 键 | 定义与单位 | 适用与解读 |
| --- | --- | --- |
| norm_mean | mean(||x_i||₂) | 全组；尺度而非分类质量 |
| intra_l2 / inter_l2 | 对 i<j、对应同类/异类的 ||x_i−x_j||₂ 求均值 | 原向量；欧氏距离受范数影响 |
| intra_cos / inter_cos | 同类/异类的 1−z_i·z_j 均值 | [0,2]；值小表示角度近 |
| alignment | mean(||u_i−v_i||₂²) | [0,4]；越低增强不变性越强，不保证类别可分 |
| uniformity | log(mean_{i<j} exp(−2||z_i−z_j||₂²)) | [−8,0]，排除自身；越负通常表示单位球更分散 |
| feat_e10 / feat_e50 | 中心化 X 的前 k 个奇异值平方 / 全部平方之和 | [0,1]，k=10/50；高值反映能量集中，不等于可读任务信息 |
| top1 | argmax 概率预测等于真实类别的比例 | 训练组；raw=null |
| auc | 按 class_ids 每类 OvR ROC-AUC 再宏平均 | 训练组；[0,1]；缺类时报错 |
| f1 | 每类 F1 宏平均 | 训练组；[0,1]；不存在预测正例的类别 F1 记0 |
| paired_cos | 对齐 ID 后 mean(z_current,i·z_raw,i) | lp/r8/r16；[−1,1]，越高同图方向越接近 |
| overlap10 | ||V_current,10ᵀ V_raw,10||_F²/10 | lp/r8/r16；[0,1]；V 为中心化特征前10个右奇异向量组成的列基 |
| head_e10 | 未中心化 LP 权重矩阵前10奇异值平方/全部平方和 | 仅 LP；不包含 bias |

raw 不含分类、配对、head 指标；random 有分类指标但无配对与 head；r8/r16 无 head_e10。不适用填 JSON null；适用但数据缺失/公式退化时直接报错，不能以 0 或任意默认值填充。零范数、仅一类、无同类对、非有限值、子空间实际秩不足10或截断点奇异值并列导致基不唯一时需核对。k 超实际谱长度时累计能量取完整谱能量1。内外距离比及余弦漂移由合表工具派生，避免重复定义。

## 3. 本地大矩阵、共享小表和图

输出路径 `evidence/<packet>/<run_id>/`。stats.csv 记录指标和同/异类配对数、范数标准差；spectrum.csv 每行是 rank、奇异值、能量比例及累计能量；LP 另有 head_spectrum.csv。tsne.png、umap.png 按共同的样本 ID 和数值类别着色；类数很多时多类别颜色相近，禁止从颜色相似推断类别相同。公开目录和返回的 evidence 清单中，PNG **仅允许 tsne.png、umap.png**；上述 CSV 和 run.json、训练组 curve.csv 仍保留（后两者从 03 已清理的输入复制）。诊断图 stats.png（类内外距离）、spectrum.png（特征谱及累计能量）和仅 LP 的 head_spectrum.png（线性头谱）保存到 `run_dir/analysis_private/`，仅供本地分析，不进入公开目录或 evidence 清单。成功重跑时清除旧版本在本次公开目录遗留的三种诊断 PNG；若存在其他非规定 PNG，报错并由负责人核查。

t-SNE 与 UMAP 分别拟合各组的未归一化 CLS；固定 seed、样本、参数及类别颜色，不对齐二维坐标，不能用两个图之间的点位置、方向、尺度直接测量漂移；仅作聚类形态辅助证据。定量结论使用全量特征指标。不同数据集与训练配方的差异不能直接归因为 SSL 目标。

配对余弦 N×N 矩阵为 `run_dir/analysis_private/paired_cosine.npy`（float32 memmap）；`ordered_ids.npy` 保存行列共同顺序，两者均本地留档。retained 由 03 提供可追溯归档编号，不含绝对路径或姓名。若运行中途失败，不使用或提交此前遗留 evidence；排查后完整重跑。

## 4. 资源及手算检查

- 所有无序样本对严格分块求和，时间 O(N²D)，距离矩阵临时内存 O(block_size²)，默认512，内存较紧用256或128。每个 float64 512×512 矩阵约2 MiB，实际同时有多份；全量特征/SVD 仍占 O(ND) 内存。配对余弦磁盘 N²×4 bytes，例如 N=10,000 约381 MiB，不能入库。
- 正四面体四个单位向量 (±1,±1,±1)/√3（符号乘积为正），每对平方距离为8/3，共6对，Uniformity=−16/3。四向量 ((1,0),(2,0),(0,1),(0,2))，前两条同类、后两条同类时范数均值1.5、类内 L2=1、类内 cosine distance=0、类间 cosine distance=1。
- 完全相同增强：Alignment=0；相反单位向量：Alignment=4。相同非退化中心化特征前10子空间重叠度为1。分块与整块应在浮点容差内一致。
- LP 理论上保持骨干冻结，实际偏差以 01 的事先判据和重复推理误差核查，不能事后任设容差。

正式输出前 03 核对预检和锁文件，检查汇总 JSON、evidence 和 retained；不得用合成测试替代实际实验。
