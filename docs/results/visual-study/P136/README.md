# P136 · Giới hạn của một dịch điểm cộng chung cho mỗi photo

**Bác H1, giữ H2 để kiểm tra tiếp.** Trong các cặp CLIP sai được FP sửa, cận dưới tỷ lệ xung đột hai chiều là 1,224% [0,828, 1,687], dưới ngưỡng 5%. Cận nhỏ chưa chứng minh rằng cộng một số cho mỗi photo có thể giải thích phần còn lại. Trong các lỗi còn lại, tỷ lệ tăng 9,048 điểm phần trăm [6,989, 11,148]. P137 tách riêng lỗi mới và đổi trọng số.

Với hai photo p và n khác lớp, để sửa chiều p đang thua cần b(p)>b(n) nếu biến đổi điểm cũ tăng theo từng hàng rồi cộng b. Đảo chiều còn lại đòi bất đẳng thức ngược. Mỗi cặp buộc bỏ ít nhất min của hai khối lượng. Cộng theo cặp là cận dưới, vì chưa tính chu trình dài hơn. Đây là giới hạn trên trọng số lỗi cũ, không phải cận mAP. Không áp dụng trực tiếp cho chuẩn hóa nhân.

|Cách đọc|Khối lượng lỗi ước lượng|Phần xung đột|Tỷ lệ % [CI95]|
|---|---:|---:|---:|
|CLIP|69,799|1,748|2,505 [1,709, 3,392]|
|NP|36,211|3,133|8,653 [6,190, 11,220]|
|FP|30,757|3,553|11,552 [8,922, 14,206]|

614.400 cặp lấy có hoàn lại, dùng đủ sketch hai lớp sau chấm. Mọi bản trùng có cơ hội riêng. Hai nửa cho 11,498 và 11,607% ở FP. Bootstrap lấy lại lớp ở cả hai đầu, 10.000 lượt, seed 42. CI có điều kiện trên cặp đã lấy. Mẫu số ước lượng lệch tối đa 0,085 điểm so với tổn thất mAP đo đầy đủ. Hòa tính theo khóa KD và không xét trong bất đẳng thức chặt. Xem plan.md, decision.json, check.py và dữ liệu tổng hợp agg.npz.
