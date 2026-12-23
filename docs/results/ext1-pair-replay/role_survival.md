# Một từ vẫn thắng sau MLP có đáng tin hơn không?

19/12/2026 giờ Bangkok · `research/photo-write-survival` trên `4922e206` · T4 · Ext‑1 phát triển. [Kế hoạch](role_survival-plan.md) ghi ngày 18/12 lúc bắt đầu vòng nghiên cứu. Đã chuyển ngày khi chấm. [GPU](../../../experiments/ext1_pair_replay/role_survival.py) · [CPU](../../../experiments/ext1_pair_replay/role_survival_report.py) · [Thống kê](role_survival.npz) · [Bảng](role_survival.txt). [Động cơ](role_normfactor.md).

**Loại ứng viên.** Dùng cùng một ảnh RGB và một lượt CLIP. Gọi a, b là phân bố từ của photo trước và sau MLP cuối, cùng prior μ. Với cùng một biến Gumbel cho một từ ở hai trạng thái, xác suất từ i thắng cả hai lần là

$$h_i=1/\sum_j\max(a_j/a_i,b_j/b_i),\quad p_i=h_i/\sum_jh_j,\quad v_i=p_i/\sqrt{\mu_i}.$$

Dùng một tích vô hướng với sketch z. Tính h chính xác bằng sắp tỷ số a/b và hai tổng tích lũy, O(V log V) mỗi photo. Không lấy mẫu, chọn top-k hay thêm tham số. Giữ cả 17.100 photo cho 14.179 sketch. Công thức nền là xác suất trùng của [Moulton và Jiang](https://arxiv.org/abs/1809.04052), kernel của [Johnson và cộng sự](https://arxiv.org/abs/2210.01883). Phần thử riêng là điều kiện hóa trong một photo khi qua MLP. Không nhận đóng góp cho công thức trùng.

| Photo | mAP | P@100 | mAP@200 |
|---|---:|---:|---:|
| Trước MLP |76,468|79,795|80,882|
| Trung bình logit |77,796|80,139|81,176|
| Cùng từ thắng |77,475|79,946|81,088|
| Sau MLP, z |78,014|80,176|81,106|

CI95 ghép theo lớp truy vấn, 5.000 lượt seed 42. So với z, −0,539 [−1,813, 0,556], chưa phân biệt được với 0. So với trung bình logit, −0,321 [−0,738, −0,015]. Trung vị tổng h là 0,602. Kiểm tra 256 phân bố nhỏ và đối chiếu truy vấn cuối mỗi batch với evaluator tham chiếu, lệch tối đa 1,79 × 10⁻⁷.

[Kiểm tra thất bại](role_survloss-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_survloss.py) · [CPU](../../../experiments/ext1_pair_replay/role_survloss_report.py) · [Bảng](role_survloss.txt). Tách AP bằng nhãn sau chấm. So với trung bình logit, thay riêng photo sai có hiệu trung bình qua hai thứ tự là −0,187 [−0,264, −0,106], âm 22 lớp. Photo đúng −0,134 [−0,549, 0,176]. So với z, cả hai khoảng chứa 0. Chưa xác định được danh tính từ gây lỗi. Không thử thêm biến thể hoặc chuyển tập.
