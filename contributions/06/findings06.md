# 06 · ImageNet-mini × MAE

以 im_mae_raw 为参照，im_mae_lp 保留了原始特征谱，末轮验证准确率为 48.27%。im_mae_r8 和 im_mae_r16 分别升至 58.30% 和 59.20%，类内外距离比均下降。但两秩在 20 轮中各领先 10 轮，最后五轮 r16 平均低 0.262 个百分点（见逐轮差值图 A）。末轮优势随比较窗口改变，单个种子不足以判断升秩能否稳定改善分类。

![逐轮差值与末轮类别距离比](curve.png)

![图 A 展示累计能量，图 B 展示验证准确率，空心点为 LoRA 峰值，实心点为末轮](spectrum.png)

[06 复核表与计算方法](review06.md) · [01 计算与原始交付 #24](https://github.com/Truman-min-show/ssl-representation-lab/pull/24)
