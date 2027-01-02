# Bỏ từ ảnh hưởng nhất trong top 32

**Hậu kiểm có nhãn.** Chọn ô, rồi chọn từ trên A. Bỏ cùng ID trên sketch ở cả hai cách đọc, chấm B rồi đảo vai.

|ΔmAP so với Q cùng điều kiện|Ext-1|Ext-2|
|---|---:|---:|
|Gốc|14,13|12,01|
|Bỏ từ ảnh hưởng nhất|14,51|6,79|
|Bỏ từ liền hạng|14,55|12,48|
|Bỏ từ đứng đầu patch|16,01|12,04|
|Bỏ tên thật nếu có|15,29|9,10|

Nhóm cả hai dưới 50 còn tăng 34,70 / 33,41 khi bỏ từ ảnh hưởng nhất. Từ đó đứng đầu ở 21,90% / 22,21% lượt, trùng tên trên nhóm có ánh xạ ở 41,22% / 23,49%. Chưa đủ bằng chứng ưu tiên một từ duy nhất.

[Khóa](PATCH_WORD_REMOVAL_PROTOCOL.md) · [A100 81a26352](patchstudy/patch_word_removal.py) · [1](patchstudy/patch_word_removal_1.json) · [2](patchstudy/patch_word_removal_2.json)
