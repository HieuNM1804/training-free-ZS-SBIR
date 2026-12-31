# P1117 | Bốn cách đọc có cùng chọn một tên sai?

Trong 137 / 136 ca ảnh nguồn đúng và sketch sai, có 98 / 91 ca cả bốn cách đọc đều sai, 44 / 53 ca cùng chọn một tên sai. Mức trùng vượt đối chứng tráo trong lớp 28,80 / 27,72 điểm phần trăm.

Hậu kiểm P1113, P1115. So CLIP gốc, FP, N49 và F49 trên tập tên ánh xạ được. Giữ chung cặp CLIP và FP rồi tráo vị trí của cặp này trong từng lớp so với N49 và F49. Trong 95 / 89 ca đủ điều kiện có ít nhất hai lỗi cùng lớp, 43 / 52 ca trùng so với kỳ vọng 15,64 / 27,33. Không lượt tráo nào đạt số quan sát trong 10.000 lượt seed 42. Nhóm trùng tên sai chiếm 3,61 / 4,77 điểm của phần mAP thiếu so với 100 trên mẫu. Đây là liên hệ có điều kiện, không phải hiệu ứng can thiệp lên mAP. Không phân biệt được nhầm do dữ liệu, text hay ảnh. Không đưa nhãn và quan hệ nguồn vào suy luận. Chạy audit.py với P1111, P1028, P1108.
