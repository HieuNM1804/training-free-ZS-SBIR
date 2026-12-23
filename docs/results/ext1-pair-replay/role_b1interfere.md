# B1 và phép khử ảnh hưởng của mẫu câu trên từng ảnh

22/12/2026 · `research/b1-role-interference` · Nền `4922e206` · Ext‑1 phát triển · [Đăng ký trước](role_b1interfere-plan.md) · [Cơ chế](../../../experiments/ext1_pair_replay/role_b1interfere.py) · [Chấm lại](../../../experiments/ext1_pair_replay/role_b1interfere_resume.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_b1interfere_ctrl.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_interfere.py) · [Báo cáo](../../../experiments/ext1_pair_replay/role_b1interfere_report.py) · [Bảng](role_b1interfere.txt) · [Kết quả](role_b1interfere_resume.npz) · [Đối chứng](role_b1interfere_ctrl.npz).

**Loại ứng viên.** Giữ CLIP B/32, 601 tên, một lượt ảnh RGB, từng ảnh độc lập và không hệ số tự chọn. Với ảnh x, mỗi tên có logit y=Dx và thay đổi v=(D−F)x giữa câu bản vẽ và câu ảnh chụp. Đặt P là chiếu lên phần bù của hai cột hằng và v. Dưới giả định nhiễu Gauss đẳng hướng chưa biết phương sai, thử xem thêm một biên độ dương riêng cho tên i giải thích được bao nhiêu phần biến thiên chưa khớp.

$$R_i=[(Py)_i]_+^2/(P_{ii}‖Py‖^2),\qquad h(x)=\operatorname{softmax}[-(601/2)\log(1-R)].$$

Tích vô hướng hai h là điểm duy nhất. Hệ số Pᵢᵢ điều chỉnh cho phần mà hướng v đã có thể giải thích ở tên i. Thay D bằng F không đổi chứng cứ trong sai số dưới 5,4 × 10⁻¹⁴. [Scharf và Friedlander](https://www.mssc.mu.edu/~daniel/mscs6960/spring2010/ScharfFriedlanderTSP94.pdf) là tiền lệ cho phép thử có nhiễu cấu trúc, [Johnson và cộng sự](https://arxiv.org/abs/2210.01883) cho kernel xác suất. Phần thử riêng là hướng thay đổi theo câu được đo trên cùng ảnh, đưa vào mô hình nhiễu của phép thử từng tên. Giả định độc lập giữa 601 logit chỉ là xấp xỉ, đặc biệt vì chúng đến từ một vector 512 chiều.

| Đầu đọc | mAP@all | P@100 | mAP@200 | Trượt top 200 |
|---|---:|---:|---:|---:|
| B1 gốc, k=601, β=30 |68,803|73,711|74,321|866|
| W₀ gốc |74,587|76,090|77,284|1.221|
| Chỉ bỏ hằng, câu đúng miền |72,802|74,444|75,762|1.116|
| Chỉ bỏ hằng, trung bình hai câu |72,565|73,855|75,448|1.220|
| Loại hướng hoán vị từ |72,585|73,969|75,561|1.266|
| Loại đúng hướng v |72,520|73,916|75,523|1.143|

So với B1, chênh là +3,717 [0,822, 6,861]. So với W₀, −2,068 [−3,639, −0,753]. So với B1 × W₀, −2,148 [−3,691, −0,711]. So với hướng hoán vị, −0,065 [−0,748, 0,684]. So với việc chỉ bỏ hằng đúng miền, −0,283 [−1,103, 0,480]. Không có bằng chứng phần tăng trên B1 do khử v. Chỉ thay sketch cho 72,232, chỉ thay photo cho 73,161, hiệu −0,930 [−2,080, 0,138]. Chưa xác nhận tác dụng hai phía khác nhau. Bootstrap ghép 25 lớp, seed 42, 5.000 lần trên cùng 17.100 photo, giữ toàn bộ bản trùng và 14.179 truy vấn.

### Kiểm tra số học

Lần chạy đầu mã `93e7f9bd2be1d474a5fd46f88f8b0f49c5002ad3135a68f79b0582143b5a5954` dừng ở kiểm tra phụ double. TorchMetrics chuyển dự đoán đã biến đổi về float32, trong khi topk của phép kiểm tra phụ dùng double. Lần chạy lại nạp đúng công thức cũ, giữ chấm float32 gốc và tách phép đo double khỏi evaluator chính thức. W₀ khớp từng AP. Sai lệch float32 so với hàng đối chiếu dưới 2,39 × 10⁻⁷. Trong kiểm tra phụ, cùng thang điểm nhưng double cho 72,519745 thay vì 72,519724. Dù 0,307% điểm ở ứng viên được làm tròn về 0,5 sau phép đổi thang, điều này không làm thay đổi quyết định.
