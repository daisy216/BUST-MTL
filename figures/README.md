# paper/figs — 论文图件（2026-12-27 更新）

本目录是投稿版图件的唯一来源。图 4/5/6 由 `make_figures.py` 从审计后的逐样本数据重算；图 3 来自当前 `desktop_bme` 根 UI 的真实截图；**图 1/2 是作者 2026-12-27 重做并替换的版本**，不再由脚本生成。完整图注、数据来源与核验见 [`../03_FIGURE_MANIFEST_AND_CAPTIONS.md`](../03_FIGURE_MANIFEST_AND_CAPTIONS.md)。

| Figure | File | Origin | Status |
|---|---|---|---|
| Fig. 1 | `fig1_software_overview.png` | 作者重绘（`D:\softwareX\picture\软件工作流程图.jpg`，1774×887） | **已替换**（2026-12-27）；PNG only |
| Fig. 2 | `fig2_architecture.png` | 作者重绘（`D:\softwareX\picture\BUST-MTL共享编码器与双任务架构.jpg`，1408×704；论文副本把 `512 ventor` 修为 `512 vector`） | **已替换**（2026-12-27）；PNG only |
| Fig. 3 | `fig3_software_interface.png/.pdf` | 真实 GUI 截图（`软著/截图预览/01、02`） | generated（350 dpi） |
| Fig. 4 | `fig4_external_validation.png/.svg/.pdf` | 逐样本重算 | generated |
| Fig. 5 | `fig5_qualitative.png/.svg/.pdf` | 真实 BUSI 图 + 参考 mask + `seg_masks_0.50` 预测 | generated |
| Fig. 6 | `fig6_error_structure.png/.svg/.pdf` | 逐样本重算 | generated |

## Rebuild

```powershell
# 只重建图 3/4/5/6（默认）；不会覆盖作者的图 1/2
& 'D:\Software\Miniconda\python.exe' 'D:\softwareX\paper\figs\make_figures.py'
```

旧代码绘制的图 1/2（2026-12-26 版）备份在 `archive_20261226/`，仅用于追溯，不用于投稿。`make_figures.py` 只读 `D:\breast`、`D:\softwareX\audit\data` 和 `desktop_bme/软著/截图预览`，不改写任何源数据。

## Notes

- **Fig. 1**：A 离线训练（1,501/374；100 epochs、batch 20、AdamW、lr 0.001、wd 0.0001、cosine；val-loss 最小 epoch 57；33.60 M）；B 交互单次前向、无 TTA、.50/.50；C 三集 6-view MS-TTA（0.85/1.00/1.15 × 原图/翻转）、.50/.50、总 1,838。图中“编码器由 BUS-BRA 训练的 nnU-Net 初始化”属实；内部 374 不是独立验证（预训练覆盖 + 患者/图像级划分混入），图注已限定为“仅用于训练与选 checkpoint”。
- **Fig. 2**：E0–E6（32–512 ch，14.16 M）、D0–D5（19.31 M）、分类头 0.132 M、总 33.60 M；红色箭头为 skip（E0→D5 … E5→D0）；输入 320×384 是**训练裁剪尺寸**，推理用原图尺寸 + pad 64（图注已说明）。`512 vector` 是论文副本的修补；**用户源 JPG/PSD 仍写 `512 ventor`，请同步修正 PSD 后重导出**。`2 Output Logits` 标在 Softmax 之后，严格说应为 2 个输出概率；图注/正文按“2-unit output”表述，建议作者在 PSD 里顺手改为 `2 Output Probabilities`。
- **Fig. 3**：两张 1920×1080 截图上下排；在 2.4 之后、3.4 中引用，实际排在第 11 页；交互单次结果与 6-view 批量结果不可直接比较。截图里的 benign(10) 为 4A/57%、malignant(1) 为 4B/64%，正文 3.4 已解释“研究分级 ≠ 诊断、置信度未校准”。
- **Fig. 5**：使用 `.50` 掩膜（`seg_masks_0.50`）；`.44` 原掩膜保留未改。高 Dice FN 例为 `malignant (26)`（Dice .932、P .06），失败例为 `malignant (173)`（Dice 0、P .73、TP）。
- **Fig. 4/6**：不含内部 BUSBRA 0.899、不含 12 项消融、不含 15×/26pp/2 倍速等未证实数字。

## Current file hashes (SHA-256)

- `fig1_software_overview.png` 1,507,270 B `2B01ECF77760D1A30B74DB2CBB72F968E2106DE2D2248E0F457FE67BA674C72A`
- `fig2_architecture.png` 982,339 B `E4709CACB62EE03B370A08AAF1E8A934B3FDCEB95F1BF9FACC0AF8BB513E7355`
- `fig3_software_interface.png` 2,709,119 B `55DE552F811CD559EAE6427745C6F1F685DB2CA40C4210151E108E909068F81E`
- `fig4_external_validation.png` 173,732 B `88C7640D0D576069C0B6FBE7FE56B5E3FE4B2815FD603D0CF4463A3B4B5BDA28`
- `fig5_qualitative.png` 572,901 B `A06D49DFAE984BAEEDF7CA7A04486E5509FA5DFA89F0BB72B5E30409C1A9CAA2`
- `fig6_error_structure.png` 97,879 B `ACD60A48890664A5108434DA37DE148796DE4F1626526648F9E80186D636FED8`
