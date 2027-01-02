# Bỏ tên thật vẫn còn từ hữu ích

**Chọn bằng nhãn trên A, chấm B rồi đảo.** Bắt chọn một từ trong 64, bỏ ID tên thật rồi bù đủ. Nhóm 13.105 / 11.064 sketch có ánh xạ.

|mAP|Ext-1|Ext-2|
|---|---:|---:|
|P376 gốc|75,31|74,96|
|FP|89,49|90,56|
|Q|87,10|89,97|
|Cực đại patch|86,12|86,87|
|FP khác lớp|24,73|28,83|
|Ngẫu nhiên|38,70|50,57|

FP hơn P376 14,18 [10,64, 18,52] / 15,60 [10,37, 22,16]. Khi giữ đủ ID trên toàn tập, bắt chọn đạt 92,69 / 92,80 so cho giữ P376 92,79 / 93,14. Chưa loại từ đồng nghĩa, chưa giải được chọn từ.

[Khóa](FP_WORD_COVERAGE_PROTOCOL.md) · [A100 6c5703a1](patchstudy/fp_word_coverage.py) · [1](patchstudy/fp_word_coverage_1.json) · [2](patchstudy/fp_word_coverage_2.json)
