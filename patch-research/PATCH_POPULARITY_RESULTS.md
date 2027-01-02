# Ô ít từ chọn có nhận ra ảnh đúng?

Độ chính xác cân bằng (%) trên các cặp đúng và sai liền hạng. Sau khi chấm, ưu tiên ảnh mà patch thắng trên sketch nhận ít phiếu từ hơn.

|Mốc xếp hạng|Ext-1|Ext-2|
|---|---:|---:|
|Max patch 1–200|53,84|54,28|
|Max patch 201–1000|62,95|58,45|
|FP 1–200|54,76|53,55|
|P376 1–200|53,04|52,12|

**Dừng.** Hàng chính có 292.607 / 518.502 cặp. Chênh so từ điển xoay +1,93 [−4,58, 7,85] / +3,62 [−1,76, 8,79]. Hạng sau có hiệu ứng, chưa chứng minh tăng mAP. Tái dựng từ pixel lệch tối đa một phiếu trên 32.875. Kiểm số ảnh đúng qua phần trăm lệch 1,43×10⁻¹⁴.

[Khóa](PATCH_POPULARITY_PROTOCOL.md) · [A100 3cb65385](patchstudy/patch_popularity.py) · [Ext-1](patchstudy/patch_popularity_1.json) · [Ext-2](patchstudy/patch_popularity_2.json)
