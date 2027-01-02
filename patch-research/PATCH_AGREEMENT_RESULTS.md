# Hướng ghi không chọn được patch tốt

Chọn một ô trong 49 từ sketch, so với từng photo FP trên toàn gallery. KD-SBIR, seed 42.

|mAP|Ext-1|Ext-2|
|---|---:|---:|
|FP|69,16|64,69|
|P376|76,44|75,32|
|Ô gần FP nhất|66,96|63,29|
|Độ lớn phần ghi riêng|62,73|56,73|
|Cùng hướng toàn bộ MLP|52,74|46,30|
|Cùng hướng phần ghi riêng|45,45|39,49|
|Tráo phần ghi riêng|31,27|28,99|

**Dừng.** So FP −23,71 / −25,20. Chọn trúng ba ô tốt nhất ở 22,19% / 16,37% sketch, dưới cách chọn gần FP 42,41% / 34,37%. Chọn tốt hơn giữa cách đề xuất và FP bằng nhãn từng sketch chỉ tăng 1,88 / 2,95.

[Khóa](PATCH_AGREEMENT_PROTOCOL.md) · [A100 e3f02110](patchstudy/patch_agreement.py) · [Ext-1](patchstudy/patch_agreement_1.json) · [Ext-2](patchstudy/patch_agreement_2.json)
