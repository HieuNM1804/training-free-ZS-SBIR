# P190 · Hai MLP sửa thứ hạng nhưng hiệu ứng giữa các bản vẽ phụ thuộc cách chọn cặp

Hai tầng đều thay đổi nhiều thứ hạng trên toàn Ext‑1. Giả thuyết chỉ đổi hệ tọa độ chung không giải thích được hiệu ứng. Tuy nhiên, chọn cặp theo CLIP và theo Psham cho kết luận trái dấu về bản vẽ hưởng lợi nhiều nhất. Dừng giải thích dựa vào nhóm bản vẽ AP cao hay thấp. Kiểm tra tiếp theo dùng toàn bộ sketch và phân biệt phép biến đổi chung với phần phi tuyến thay theo patch.

|Đầu đọc FP trước và sau|mAP|Δ mAP và CI95|Phần từ sau hạng 1.000 của CLIP|Cặp sửa / hỏng|Ảnh đúng vào / ra top 200|
|---|---|---|---:|---|---|
|MLP 10|43,308 → 66,865|+23,557 [19,151, 28,046]|+14,133|12.083.384.269 / 2.714.295.036|904.415 / 414.913|
|MLP 11|61,899 → 69,159|+7,260 [4,539, 10,013]|+5,237|5.264.865.777 / 3.163.531.277|661.805 / 549.992|

Hai đoạn cách nhau bởi attention 11 nên không cộng để báo mức tăng phương pháp. So mức sửa ròng theo xác suất ảnh đúng vượt ảnh sai, lấy bản cao trừ bản thấp rồi cộng hai tầng, chọn bằng Psham cho +2,93 [0,84, 5,24] điểm phần trăm, chọn bằng CLIP cho −2,47 [−4,22, −0,74]. H1, H3 đạt. H2, H4, H5 trượt. Tác động riêng từng miền chưa rõ.

Hậu kiểm 142 đoạn P144. Dùng nguyên thứ tự KD với ảnh trùng. Đảo chiều so sánh lưu ở MLP11 và kiểm tra qua thay đổi so với CLIP theo từng ID. Kiểm tra đảo gallery ở P144 còn sai khác số học. Hai tập P188 đã khảo sát cùng Ext‑1. Bootstrap ghép 25 lớp, 10.000 lượt seed 42. Chạy audit.py tại workspace và check.py với P188. [Khóa](plan.md) · [Số liệu](decision.json)
