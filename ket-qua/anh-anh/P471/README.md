# P471 · Hai block gần nhau có cùng tác dụng lên retrieval?

**Loại** điều kiện chọn theo tính liên tục ở độ sâu. P370 đã chấm hiệu quả từng can thiệp trên hai nửa gallery khi giữ xác suất tên thật và dãy xác suất. Tính tích hạng giữa hai nửa cho cặp block cách 1 và 2, rồi lấy hiệu, chuẩn hóa bằng phương sai hạng. Đã trừ trung bình riêng của lớp theo từng block. Chỉ dùng sketch có tên trong từ điển, 920 / 720. Đây là thống kê hạng, không phải mAP.

|Hiệu cách 1 trừ cách 2|Ext-1|Ext-2|
|---|---:|---:|
|Ngắt thật|0,0679|0,0429|
|Quay giữ Gram|0,1291|0,0518|
|Ngắt trừ quay, CI ghép lớp|−0,0612 [−0,0795, −0,0408]|−0,0089 [−0,0339, 0,0147]|
|Ngắt trừ quay giữ cả top 32|−0,0282 [−0,0552, 0,0004]|−0,0076 [−0,0342, 0,0163]|

Tín hiệu giống nhau giữa block gần cũng có khi đổi hướng ngẫu nhiên. Chưa thể quy hiệu ứng cho ngữ nghĩa ở các tầng lân cận. Mỗi sketch có một lần quay cho mỗi đối chứng. Hai nửa gallery có thể có ảnh trùng. Phân tích phụ nhóm trượt 32 bỏ 1 sketch Ext-2 do lớp chỉ có một mẫu trong nhóm. Dùng `python -B report.py` với P350, P370 và P376. [Kết quả](depth.csv).
