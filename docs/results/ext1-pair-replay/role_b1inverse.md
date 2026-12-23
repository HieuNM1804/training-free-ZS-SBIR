# Cải tiến trực tiếp B1, vòng đầu trên cùng 601 tên

22/12/2026 · Phát triển Sketchy Ext‑1 · Hai Tesla T4 · Nền Git `4922e206`. CLIP ViT‑B/32 khóa. Dùng [B1 theo contrasts.md](../fixed-prefix-routing/contrasts.md), đủ 601 tên, k=601 và β=30. Tất cả thí nghiệm ở đây chỉ truy cập các trường vector ảnh và 601 tên của cache gốc. Không thêm từ, ảnh seen, gradient, chuyển xám, augmentation, ghép điểm hay thống kê gallery vào trích xuất. Giữ đủ 14.179 sketch và 17.100 photo gồm các bản trùng. Hai độ sâu đều thuộc Ext‑1.

## 1. Đảo phân bố tên về một vector ảnh

`research/b1-inverse-role` · [Thiết kế](role_b1inverse-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_b1inverse.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/check_role_inverse.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1inverse_report.py) · [Bảng](role_b1inverse.txt) · [Đầu ra](role_b1inverse.npz) · [Đối chứng](role_b1inverse_ctrl.npz).

Gọi p là phân bố từ do B1 tạo từ sketch, A là ma trận đích sau khi bỏ hai trục và đổi thang phổ. B1 gửi y₀ = normalize(Aᵀp) tới gallery. Khi dùng ma trận text photo gốc F để đọc lại y₀, không có bảo đảm 100Fy₀ giữ chênh log xác suất giữa hai từ. Ứng viên giữ p, chỉ thay bộ giải mã bằng nghiệm trong quả cầu đơn vị khớp tốt nhất với log p đã trừ trung bình. Dùng [phép giải phổ](role_span.md) không gradient, không chọn hệ số. Mọi nghiệm đều trên biên.

| Cách giải mã | RMS logit | Giữ tên đầu | Giữ thứ tự cặp tên | mAP@all | mAP@200 |
|---|---:|---:|---:|---:|---:|
| B1 gốc |4,067|73,62%|86,64%|68,803|74,321|
| Đảo có ràng buộc chuẩn |0,122|87,40%|97,37%|34,586|51,948|
| Đảo tự do rồi chuẩn hóa |1,054|89,34%|97,65%|5,664|8,291|
| Tổng vector F theo p rồi chuẩn hóa |4,253|30,59%|65,35%|31,753|47,920|

Thứ tự cặp tính trên tất cả hai tên khác nhau, cân theo tích xác suất B1 và cho hòa nửa. Các chỉ số đo độ trung thành với **dự đoán của B1**, không dùng tên lớp thật. Đọc qua F, ứng viên tăng 10,728 điểm phần trăm giữ thứ tự cặp ở 25/25 lớp, đồng thời làm giảm 34,217 mAP [−38,508, −30,009], giảm ở 25/25 lớp. Chỉ 798 truy vấn tăng AP so với 13.381 giảm. Khi đọc lại bằng ma trận T đã loại hai trục, mức giữ thứ tự cặp vẫn tăng nhưng mức giữ tên đầu giảm. Cần nêu rõ phép đọc khi nói về độ trung thành.

**Loại bộ giải mã đảo.** Việc tái tạo xác suất với bộ phân loại text và việc đưa một photo đúng lên trước photo sai yêu cầu hai tính chất khác nhau của vector. Với F có số điều kiện khoảng 276.319, nghiệm không ràng buộc có trung vị chuẩn 217,91. Ràng buộc loại được phần lớn suy giảm của việc chuẩn hóa sau, nhưng không làm nghiệm trở thành hướng phân biệt tốt. Không kết luận rằng mất thứ tự tên luôn giúp tìm ảnh.

## 2. Xác suất tên hay cách đọc photo?

`research/b1-name-channel` · [Thiết kế](role_b1channel-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_b1channel.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1channel_report.py) · [Bảng](role_b1channel.txt) · [Xác suất B1](role_b1channel.npz) · [Xác suất W₀](role_b1channel_w.npz).

Với một photo chuẩn hóa g, điểm B1 bằng pᵀAg/‖Aᵀp‖. Do mẫu số chỉ phụ thuộc sketch, B1 hoạt động như bộ chấm tuyến tính trên từng tên phía photo. W₀ dùng phân bố CLIP gốc từ 601 tên ở hai phía. Bảng nhân tố giữ hoặc thay từng phía, chấm riêng từng ô. Không có cột nào dùng tích điểm giữa hai hệ.

| Suy luận tên sketch | Đọc photo | mAP@all | P@100 | mAP@200 | Không ảnh đúng trong 200 |
|---|---|---:|---:|---:|---:|
| B1 |B1|68,803|73,711|74,321|866|
| B1 |W₀|71,810|74,026|76,196|1.314|
| W₀ |B1|68,951|73,366|73,889|1.034|
| W₀ |W₀|74,587|76,090|77,284|1.221|

Thay riêng bộ đọc photo tăng 3,008 mAP [−1,084, 6,795] và có thêm 448 truy vấn trượt toàn bộ 200 hạng đầu tính theo chênh số lượng. Đổi riêng suy luận tên tăng 0,148 [−1,467, 1,666]. Tương tác giữa hai phía +2,629 [0,286, 5,672] ở @all, +1,519 [−0,514, 4,024] ở @200. Trung bình qua hai thứ tự thay, thay bộ giải mã đóng góp 4,322, thay suy luận tên đóng góp 1,463. Hiệu hai đóng góp +2,860 [−0,466, 5,958] chưa xác nhận bộ giải mã chi phối.

Xác suất lớn nhất trung bình của B1 là 0,148 và W₀ là 0,366, cùng tên đứng đầu ở 74,02% truy vấn. [Đối chứng thứ tự và dãy giá trị](role_b1spectrum-plan.md) kiểm tra nguyên nhân tương tác. Bootstrap ghép 25 cụm lớp 5.000 lần seed 42, giữ gallery cố định. B1 và W₀ được tái lập đúng từng AP. Sai số số học của phép viết lại B1 dưới 4,2 × 10⁻¹⁶ trên mẫu đầu. Sai khác với evaluator gốc dưới 2,4 × 10⁻⁷ trên hàng đối chiếu.
