# Tách phần mọi patch cùng đọc và phần riêng của CLS

22/12/2026 · `research/cls-conditional-attraction` từ `4922e206` · Ext‑1 phát triển, đủ 14.179 sketch và 17.100 photo, giữ bản trùng. [Động cơ](role_crosswrite.md) · [Đối chứng sau projection](role_pcp.md).

Bài [Sinkformers, AISTATS 2022](https://proceedings.mlr.press/v151/sander22a.html) chuẩn hóa cột và hàng của attention. [SC‑CLIP](https://arxiv.org/abs/2411.15869) nêu hiện tượng token bất thường thu hút patch. Ở đây kiểm tra giả thuyết hẹp hơn về truy vấn CLS trong CLIP cố định. Tách chính xác trong không gian logit thay vì giả định các đích được chọn đều nhau. Với Q và K sau phép chiếu attention, c là CLS, P gồm 49 patch, từng head block 12,

$$L_{ij}=Q_i K_j^T/8,\quad b_j=\frac1{49}\sum_{i\in P}L_{ij},\quad d_j=L_{cj}-b_j.$$

Đọc D bằng softmax(d) trên P với tổng khối lượng cũ từng head, giữ nguyên cạnh CLS tự đọc. Đối chứng B chỉ dùng b. Tương đương tách phân bố đọc patch thành tích chuẩn hóa giữa trung bình nhân phân bố 49 patch và tỷ số riêng của CLS. Thành phần d bất biến với mọi offset theo cột áp lên toàn bộ hàng, xét trong phân bố có điều kiện trên patch. Đây là phép tách, không đồng nhất với Sinkhorn. Nếu cột được nhiều token cùng chọn mang nhiễu thì D phải cải thiện retrieval so gốc và thắng B. Đối chứng B kiểm tra chiều ngược. Tại mỗi nhánh yêu cầu ≥1,50 điểm mAP@all so gốc và CI95 dương cho cả hai hiệu. Nếu trượt, không quét layer hay trọng số. Phân tích phụ sau chấm tính trần chọn tốt nhất của A,D,B theo AP có nhãn để quyết định có cần nghiên cứu cách chọn. Không dùng nhãn ở inference.

Kiểm chứng tái dựng vector CLS, tổng xác suất từng head, đối chiếu q riêng với công thức hiệu q, đo divergence Jensen–Shannon D và B so hàng gốc. Giữ nguyên gallery, hai từ điển tách biệt, không gradient, augmentation hay reranking. Kaggle T4 0 B1 và 1 Z. Bootstrap 5.000 lần, 25 cụm lớp ghép, seed 42. Phép trừ trung bình query tự nó chưa có đủ novelty. Không khẳng định hiệu ứng là riêng miền sketch khi chưa đối chiếu trên photo.
