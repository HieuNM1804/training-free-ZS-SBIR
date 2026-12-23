# Mã theo lượng thông tin hoán đổi gần như rút được về một số mỗi tên

22/12/2026 · `research/b1-swap-information` · Nền `4922e206` · Ext‑1 phát triển · [Kế hoạch](role_b1swap-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_b1swap.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_b1swap_ctrl.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_swap.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1swap_report.py) · [Bảng](role_b1swap.txt) · [Kết quả](role_b1swap.npz) · [Đối chứng](role_b1swap_ctrl.npz).

**Loại cả hướng.** CLIP B/32 gốc, mỗi ảnh RGB qua ViT một lần. 601 tên như B1. Không ảnh seen hay thông tin từ gallery để tạo mô tả. 14.179 truy vấn và toàn bộ 17.100 photo gồm mọi bản trùng. Không dò tham số.

[Phân tích mất AP](role_b1risk.md) cho thấy một cặp tên có thể biểu hiện đúng tương quan ở cả ba ảnh nhưng xếp hạng thực vẫn sai. Với p là softmax logit ℓ từ một ảnh, mã đề xuất biểu diễn mọi cặp i<j bằng dấu ưu tiên nhân căn độ phân kỳ KL giữa p và p với hai tọa độ bị tráo. Việc tráo chỉ định nghĩa công thức, không gọi lại CLIP. Vector cuối h chuẩn hóa L2.

$$a_{ij}=\operatorname{sgn}(\ell_i-\ell_j)\sqrt{(p_i-p_j)(\ell_i-\ell_j)},\qquad h=a/‖a‖_2.$$

Mã hóa có trọng số trên cặp hạng có tiền lệ trong [Jiao và Vert, ICML 2018](https://proceedings.mlr.press/v80/jiao18a.html). Mức thay đổi thông tin phụ thuộc cả xác suất và logit của từng ảnh, nên có thể thay đổi khi thứ tự giữ nguyên. Câu hỏi về tính mới chỉ có ý nghĩa nếu thay đổi này giúp truy hồi.

## Đối chứng rút gọn

Cho hⱼᵢ=−hᵢⱼ. Đặt uᵢ=Σⱼ hᵢⱼ / √601. Phép chiếu trực giao của h lên các hiệu thế vô hướng là (uᵢ−uⱼ)/√601. Vì Σᵢuᵢ=0, tích của hai vector u đúng bằng tích của hai thành phần chiếu. Không chuẩn hóa thêm u. Phép phân rã liên quan tới [HodgeRank](https://arxiv.org/abs/0811.1067). Đối chứng khác thay KL bằng khoảng cách Hellinger. Khi đó có thể tính trực tiếp cosine của căn p trừ trung bình. Với cả hai đối chứng, mã lưu còn 601 số.

| Biểu diễn | mAP@all | P@100 | mAP@200 | Trượt toàn bộ top 200 |
|---|---:|---:|---:|---:|
| B1 gốc |68,803|73,711|74,321|866|
| W₀ gốc |74,587|76,090|77,284|1.221|
| B1 × W₀ |74,668|76,966|77,673|—|
| Tráo hai tên, KL |72,945|74,796|75,493|681|
| Phần chiếu |72,938|74,783|75,483|681|
| Hellinger |72,800|74,832|75,509|672|

MVP hơn B1 +4,142 [1,622, 6,632] và kém W₀ 1,642 [−1,354, 4,311]. So với B1 × W₀, hiệu −1,723 [−3,743, 0,491]. Như vậy mức tăng so với B1 không đủ căn cứ để công nhận giải pháp.

Phần ngoài phép chiếu chiếm trung bình 0,893% bình phương độ dài trên sketch và 0,998% trên photo. Tác dụng lên mAP là +0,00743 [0,00215, 0,01352], dương 21/25 lớp. Hơn Hellinger +0,145 [−0,052, 0,357] và kém 0,016 ở @200. Không đạt ngưỡng giữ về độ lớn hoặc lợi ích riêng. Mã đủ tốn 180.300 số mỗi ảnh và dùng tối đa 11,234 GB theo bộ cấp phát PyTorch trên T4 cho cách chạy theo lô này. Cả hai đối chứng cùng tiến trình dùng 0,900 GB. Sai số các đẳng thức dưới 1,9 × 10⁻¹¹, sai khác khi đối chiếu evaluator dưới 1,79 × 10⁻⁷. CI95 ghép 25 lớp truy vấn 5.000 lần seed 42, giữ nguyên gallery.

Trường hợp biết trước AP để chọn W₀ hoặc mã mới theo từng sketch còn tăng tối đa 2,303 điểm so với W₀. Đây là kiểm tra bổ sung sau khi lập kế hoạch, không phải thuật toán hoặc chứng cứ có thể đạt mức tăng đó.
