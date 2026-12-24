# P123 · Thay cách đọc sketch có làm một photo hấp dẫn nhiều lớp cùng lúc?

**Bác dự đoán ban đầu.** Khi đổi phía sketch, biến thiên cosine của cùng photo ở lớp đúng và các lớp sai đi cùng chiều mạnh hơn khi đổi phía photo. Chưa suy được hướng tác động lên AP. [P124](../P124/plan.md) kiểm tra trực tiếp trên các bộ ba.

Giữ 49 patch và checkpoint P109. NP dùng query CLS tự nhiên. Qfix thay bằng query từ CLS đầu vào ở sketch, Pfix ở photo. Trong lớp photo, tính Pearson trên các ID ảnh giữa thay đổi trung bình của lớp sketch đúng và thay đổi trung bình đều của 24 lớp còn lại. Trung bình đều 25 lớp photo. CI95 bootstrap 10.000 lần, seed 42, giữ các lớp sketch làm tham chiếu.

|Đại lượng|Qfix − NP|Pfix − NP|Chênh P trừ Q [CI95]|
|---|---:|---:|---:|
|mAP@all, điểm|+3,131|+2,922|−0,209 [−1,621, 1,084]|
|r thay đổi cosine|0,794|0,356|−0,439 [−0,532, −0,351]|
|r thay đổi tần suất top 200|0,330|0,275|−0,055 [−0,106, −0,007]|
|r cosine sau kiểm soát|0,746|0,292|−0,454 [−0,552, −0,357]|
|r top 200 sau kiểm soát|0,233|0,256|+0,023 [−0,027, 0,071]|

Hai hàng cuối là hậu kiểm chiếu vuông góc khỏi hằng số và hai mức ban đầu tương ứng trong từng lớp. Không dùng để truy hồi. Bỏ liên kết ảnh nguồn lúc tính thống kê cho cùng kết luận. Chia xen kẽ các truy vấn, đo vai đúng ở nửa A và sai ở nửa B cho r cosine 0,792 so với 0,355. Đảo lại 0,796 và 0,357. Mỗi nửa dùng mẫu số toàn lớp chia hai cho phía sai, có sai lệch một mẫu giữa hai nửa ở lớp lẻ. Không coi là kiểm chứng độc lập ngoài tập.

[Khóa](plan.md) · [Quyết định](decision.json) · Chia đôi (tệp cục bộ) · Kiểm soát (tệp cục bộ) · [Cặp và ảnh top 200](../P109/README.md). Kaggle offline, 14.179 sketch đơn, đủ 17.100 photo. Đối chiếu AP với P109 sai số dưới 2×10⁻⁷, số hit top 200 khớp. Nhánh `research/visual-role-change` tại `abb8a7cb`, chạy `roles.py`, `replicate.py`, `partial_role.py` từ gốc. Chỉ dùng nhãn sau chấm.
