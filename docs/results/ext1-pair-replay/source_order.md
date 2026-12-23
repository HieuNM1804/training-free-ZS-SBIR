# Khi ảnh nguồn vẫn đứng cao trong lớp nhưng cả lớp tụt hạng

Sketchy Ext‑1, nhánh `research/redraw-path-interchange` trên `e04f01ef`. [Thiết kế](source_order-plan.md) · [GPU](../../../experiments/ext1_pair_replay/source_order.py) · [Dữ liệu](source_order.npz) · [CPU](../../../experiments/ext1_pair_replay/source_order_report.py) · [Kết quả](source_order.txt). Cân nguồn khi ghép, 5.000 bootstrap 25 lớp truy vấn, seed 42, giữ gallery cố định.

Trong 5.903 cặp từ 1.016 ảnh, so bản sai ở năm trạng thái với bản nhận đúng lớp ở trạng thái cuối của [phép đo theo lớp](redraw_peak.md). AP của R thấp hơn 54,04 điểm. Ảnh nguồn thắng ít hơn 15,45 điểm phần trăm khi so với ảnh sai, các ảnh đúng khác giảm 18,03 điểm. Khi chỉ so ảnh nguồn với các ảnh đúng khác, chênh là −1,61 [−4,12, 0,88] điểm, hoặc +2,03 [−0,39, 4,73] nếu chỉ dùng 99 nguồn còn lại. Chưa thể kết luận tương đương. Việc phân nhóm đã dùng độ khớp lớp, nên các hiệu trên không đo tác động nhân quả của nét vẽ.

Với từng ảnh sai n đứng trước ảnh đúng p, chi phí là 1/(hạng p × số ảnh đúng). Trên toàn tập, 27,474 điểm mất AP chia thành 7,931 khi n < p ≤ s, 5,922 khi n < s < p và 13,621 khi s < n < p, với s là ảnh nguồn. Trường hợp cuối còn 10,079 nếu lấy kỳ vọng trên 100 nguồn cùng lớp. Không dùng các nguồn làm truy vấn mới, không đổi hạng.

[Thiết kế phân rã](source_profile-plan.md) · [GPU](../../../experiments/ext1_pair_replay/source_profile.py) · [Dữ liệu](source_profile.npz) · [CPU](../../../experiments/ext1_pair_replay/source_profile_report.py) · [Kết quả](source_profile.txt)

Độ vượt so với kỳ vọng trên tăng 4,99 điểm ở bản khó. Tách đối xứng giữa thay vị trí của s trong 100 nguồn (0,56) và thay hàm chi phí tại mỗi vị trí (4,43). Đây là phân rã mức vượt, không phải phân rã toàn bộ 54,04 điểm. Sau khi chia theo 1−AP, chênh đóng góp còn 1,18 [−0,48, 2,85] điểm. Trên toàn bộ 35.852 cặp hướng theo AP của B1, chênh sau chuẩn hóa là 1,22 [0,52, 1,93]. Chưa có bằng chứng đủ mạnh để coi lỗi tìm đúng nguồn là nút thắt chính của mAP lớp.

[Kiểm tra trực tiếp](../../../experiments/ext1_pair_replay/source_order_check.py) khớp [5.462 trường hợp](source_order_check.txt).
