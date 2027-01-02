# Patch tốt nhất chọn text

Mỗi sketch dùng một ô trong 49. Giữ photo B khi so phân bố từ. [Vị trí](patchstudy/oracle_text_ids_both.json) của 26.873 sketch khớp thí nghiệm [ảnh–ảnh](patchstudy/phmax_report.md).

|mAP toàn gallery|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|FP|69,16|64,69|
|P376|76,44|75,32|
|Ô gần FP → text|72,51|63,65|
|Tốt nhất ảnh–ảnh → ảnh|83,16|85,97|
|Cùng ô → text|87,21|77,32|
|Cùng ô → từ đầu|75,81|66,26|
|Tốt nhất qua text → text|90,62|93,06|

**Bốn hàng cuối dùng nhãn.** Chọn trên A, chấm B rồi đảo chiều, ô thắng ảnh–ảnh qua text đạt 87,23 / 78,99. Chọn theo text đạt 90,60 / 86,69, hơn P376 cùng nửa 14,13 [10,81, 17,95] / 12,01 [7,38, 17,00]. Chưa có bộ chọn không nhãn tương đương.

[Khóa](ORACLE_PATCH_TEXT_PROTOCOL.md) · [Bảng](patchstudy/oracle_text_summary.csv) · [Kiểm tra](ORACLE_PATCH_TEXT_AUDIT.md) · [Ext-1](patchstudy/oracle_text_report_1.json) · [Ext-2](patchstudy/oracle_text_report_2.json)
