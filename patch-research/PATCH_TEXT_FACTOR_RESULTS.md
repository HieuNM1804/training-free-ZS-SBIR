# Thay thứ tự từ ngoài hạng nhất

**Hậu kiểm dùng nhãn.** Cố định ô thắng qua text ở A, chấm B rồi đảo vai. Hai cột là mAP.

|Đổi ở Q|Ext-1|Ext-2|
|---|---:|---:|
|Giữ P376|76,47|74,68|
|Chỉ đổi chỗ hai từ đứng đầu|79,41|77,40|
|Chỉ thứ tự sau hạng nhất|82,69|83,49|
|Chỉ dãy xác suất|74,43|71,38|
|Giữ từ đầu Q, còn lại theo patch|86,46|83,81|
|Toàn bộ patch|90,60|86,69|
|Kỳ vọng chọn đều top 3 theo AP|86,31|83,48|

Giữ từ đầu Q vẫn tăng 9,98 [7,59, 12,64] / 9,13 [5,31, 13,13]. Ép chọn patch vốn cùng từ đầu nếu có, thiếu thì giữ Q, giảm 0,94 / 2,91. Tiếp theo tách đổi thành viên với đổi thứ tự trong top 32.

[Khóa](PATCH_TEXT_FACTOR_PROTOCOL.md) · [A100 6c28fae5](patchstudy/patch_text_factor.py) · [1](patchstudy/patch_text_factor_1.json) · [2](patchstudy/patch_text_factor_2.json)
