# Suy giảm ở MLP 11 có đủ để chọn cách đọc block cuối?

22/12/2026 · `research/b1-penultimate-write` · Nền `4922e206` · Ext‑1 phát triển · [Thiết kế](role_b1penult-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_b1penult.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_b1penult_w.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_penult.py) · [Báo cáo](../../../experiments/ext1_pair_replay/role_b1penult_report.py) · [Bảng đủ](role_b1penult.txt) · [B1](role_b1penult.npz) · [W₀](role_b1penult_w.npz).

**Loại can thiệp và hướng chọn đường chỉ dựa vào tên đứng đầu.** [Điểm tên đầu H](role_b1trace.md) giảm 10,07 điểm trên sketch ở B1 và 12,15 điểm ở W₀ khi đọc ngay sau MLP 11. H chỉ đo một tên ở vị trí đó. Để kiểm tra tác dụng ở đầu ra, giữ 49 patch gốc sau block 11, thay riêng lần ghi m của MLP vào CLS. Gọi u là CLS ngay trước lần ghi. Đầu vào cho MLP cuối là

$$h_{ij}=u+i m+\operatorname{Attn}_{12}(u+j m,Z).$$

i giữ hoặc tắt đường cộng trực tiếp, j điều khiển CLS dùng trong attention, gồm cả key và value của CLS. Các cột dùng độc lập cùng 601 tên, không ghép điểm. Điểm chính thức trên ảnh RGB, đủ 14.179 sketch, 17.100 photo giữ bản trùng. Hai lượt trên T4 khớp SHA‑256 ở tất cả sáu tensor đọc CLS. Hai điểm gốc khớp từng truy vấn.

| i j | B1 @all | B1 @200 | W₀ @all | W₀ @200 |
|---|---:|---:|---:|---:|
| 0 0 |68,871|73,779|73,935|76,283|
| 0 1 |69,093|74,642|74,333|76,874|
| 1 0 |68,453|73,759|73,740|76,210|
| 1 1 gốc |68,803|74,321|74,587|77,284|

Qua hai thứ tự thay, đường trực tiếp làm B1 đổi −0,354 [−1,244, 0,512] và W₀ +0,029 [−0,938, 0,993] ở @all. Đường qua attention lần lượt +0,286 [−0,491, 1,040] và +0,623 [−0,126, 1,415]. Bỏ riêng đầu vào attention khi giữ nguyên đường trực tiếp làm W₀ giảm 0,848 [0,063, 1,687]. Trên 6.948 sketch mà H của W₀ giảm qua MLP 11, mức giảm cục bộ trung bình 26,02. Tác động trực tiếp và qua attention lên AP trung bình trong nhóm lại là +0,297 và +0,695, cả hai đóng góp trên toàn tập có CI chứa 0. Không đạt giả thuyết về hai tác dụng trái dấu. Tách đường qua attention và đường trực tiếp đã có tiền lệ ở [Second-order lens](https://arxiv.org/abs/2406.04341). Không nhận phép tách này là phương pháp mới.

## Giới hạn của quyết định theo từng truy vấn

[Đăng ký sau phép đo chính](role_b1signalbound-plan.md) · [Mã và kiểm thử duyệt hết](../../../experiments/ext1_pair_replay/role_b1signalbound_report.py) · [Kết quả](role_b1signalbound.txt). Nếu mỗi nhóm phải chọn chung một trong bốn trạng thái, cận tốt nhất có nhãn là tổng trên các nhóm của tổng AP lớn nhất trong nhóm, chia số truy vấn. Các giá trị dưới đây là giới hạn trên cùng mẫu với quyền truy cập mọi AP, không dùng làm nhận diện.

| Thông tin cho phép chia nhóm | B1 tối đa | W₀ tối đa |
|---|---:|---:|
| Dấu thay đổi H |69,143|74,629|
| ID tên đầu trước và sau MLP 11 |69,531|74,740|
| Lớp thật |70,575|75,870|
| Lớp thật và hai ID |70,841|76,002|
| Toàn bộ AP riêng từng truy vấn |71,834|77,083|

Mức 76,002 vẫn thấp hơn 76,168 trên Ext‑1 dù có 346 nhóm, 107 nhóm chỉ gồm một bản vẽ. Cận tăng của việc chỉ bật hoặc tắt đường trực tiếp khi giữ attention như cũ là 1,387 điểm với W₀. Nếu cho phép cả bốn lựa chọn và dùng thông tin khác về ảnh, cận tăng 2,495 không loại được mọi khả năng. Chưa có cơ chế quan sát được để lấy mức tăng này. Khoảng ghép 25 lớp, 5.000 lần seed 42.

**Điểm đáng chú ý.** Ở W₀, trước MLP 11 có 47 tên khác nhau từng đứng đầu ở sketch. Sau MLP chỉ còn 16 tên và “poster” chiếm 12.468/14.179 truy vấn. B1 có 88 và 37 tên ở hai thời điểm, “poster” chiếm 49,22% sau MLP. Đầu ra cuối của W₀ lại có 404 tên và B1 có 365. [Kiểm tra phân biệt từng cặp tên](role_b1auc-plan.md) tách thiên lệch thứ tự khỏi năng lực phân biệt ảnh.
