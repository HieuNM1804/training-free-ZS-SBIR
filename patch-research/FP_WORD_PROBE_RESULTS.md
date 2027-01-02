# Từ dự đoán chưa thay được ảnh đúng

**Dừng.** Trên toàn gallery, phân bố từ chọn patch kém P376 bốn bản 40,82 / 44,92 điểm.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| P376 bốn bản | 78,62 | 78,90 |
| Từ đầu chọn patch | 62,73 | 60,59 |
| Toàn bộ phân bố chọn patch | 37,80 | 33,98 |

Chẩn đoán trên 23/25 và 18/21 lớp có tên khớp từ điển. Biết tên đúng đạt 72,84 / 70,74. P376 bốn bản trên chính nhóm đó đạt 77,62 / 79,18. Chênh lệch có khoảng tin cậy 95% dưới 0 ở cả hai split.

[Thiết kế](FP_WORD_PROBE_PROTOCOL.md) · [Mã b16ad8be](patchstudy/fp_word_probe.py) · [Ext-1](patchstudy/fp_word_probe_1.json) · [Ext-2](patchstudy/fp_word_probe_2.json)
