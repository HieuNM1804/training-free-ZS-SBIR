# P196 · Lợi thế của key trải trên nhiều ảnh, kể cả khi ảnh nguồn luôn đứng đầu

Hậu kiểm P194 trên đủ 14.179 truy vấn Ext‑1, 17.100 photo. Đã biết điểm trước khi khóa câu hỏi phụ. CI95 ghép theo 25 lớp, 10.000 lượt seed 42. Hai so sánh khớp góc tại M trên từng ảnh. Xem [kế hoạch](plan.md) và [số liệu](decision.json).

|Đại lượng|K trừ VK|KV trừ V|
|---|---:|---:|
|ΔmAP gốc|3,063|3,330|
|Cận dưới nếu đưa nguồn lên đầu cả hai|2,965 [1,741, 4,372]|3,233 [1,528, 5,053]|
|Cận dưới nếu V được thêm tối đa 5 ảnh đúng|1,293 [0,096, 2,677]|1,560 [−0,114, 3,349]|
|Tỷ lệ truy vấn sửa rộng|26,51%|29,01%|
|Tỷ lệ truy vấn hỏng rộng|9,54%|14,11%|
|Điểm đóng góp của hai nhóm cộng lại|2,146|2,569|

Gọi t là số cặp sửa trừ hỏng sau khi trừ phần của ảnh nguồn. Với R ảnh đúng và N ảnh sai, t dương đòi hỏi ít nhất ceil(t/N) ảnh đúng ngoài nguồn vượt ròng nhiều ảnh sai hơn và ceil(t/(R−1)) ảnh sai bị vượt ròng bởi nhiều ảnh đúng hơn. Sửa rộng khi cả hai cận vượt 5. Đổi dấu t để tính hỏng rộng. Đây là thay đổi quan hệ, không đếm số điểm ảnh cần sửa.

H1, H3, H5 đạt. H2 và H4 trượt. Chọn nhóm theo dấu t có thiên lệch. Khi chỉ dùng độ lớn, đóng góp của cả hai nhóm trừ nửa hiệu chung vẫn là 0,614 [0,130, 1,279] và 0,904 [0,169, 1,758]. Kết quả không xác định nguyên nhân và không vượt Psham. Chạy audit.py với P194, P184 và mã P195. Chạy check.py với agg.npz để kiểm tra lại khoảng tin cậy.
