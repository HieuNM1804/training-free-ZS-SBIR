# Vì sao độ phân tán tại đầu vào và trong attention đảo chiều?

19/12/2026 · `research/spatial-write-coupling` trên `4922e206` · Ext‑1 phát triển · Kaggle T4. Đã thấy v(conv + pos) trung bình 1594,74 ở sketch và 726,19 ở photo nguồn, nhưng Δ log v(X) ở lớp 1 sau ln₁ lại dương theo chiều photo trừ sketch. Trung bình và log có thể đổi hướng vì phân phối. Xác định bằng cùng thước đo ở tất cả vị trí. [Nghiên cứu trước](../patch-input-domain/README.md) tách bộ lọc thành phần đồng đều và chi tiết. Ở đây tách trực tiếp biến thiên không gian của token, không phân tích pixel.

Với token tᵢ là đầu ra conv1 cộng vị trí, trừ trung bình kênh của nó để được xᵢ. Đặt rᵢ=‖xᵢ‖, uᵢ=xᵢ/rᵢ và v(x) là trung bình bình phương độ lệch của 49 vector so với tâm. Dùng tích vô hướng để tính chính xác

$$v(x)=\operatorname{Var}_i(r_i)+\tfrac12\mathbb E_{i,j}r_i r_j\|u_i-u_j\|^2.$$

Tách số hạng thứ hai thành $(\mathbb E r)^2 v(u)$ cộng hiệp phương sai dư. Đo thêm tỷ lệ của hai hạng đầu với v(x). Giữ cả 49² cặp kể cả đường chéo. Không dùng nhãn để sửa tensor. Xác định nơi đảo dấu Δ log v qua các bước conv + pos, trừ trung bình kênh, trước gain ln_pre, sau gain ln_pre, trước gain ln₁ block 1, sau gain ln₁. Đối chiếu thống kê đã có ở [12 block](role_bindingdepth.txt). Kiểm tra trường hợp r bằng 0 và tác động epsilon. Đo hiệu trực tiếp trên từng nguồn cùng cách cân như trước.

Dự báo đảo chiều đã xảy ra khi chuẩn hóa độ dài token trong ln_pre, trước bất cứ trao đổi giữa các patch nào, và cả hai dấu log trước, sau khác 0 theo CI95 ghép 25 lớp. Nếu chênh chỉ xuất hiện sau gain thì không quy cho chuẩn hóa độ dài. Nếu chênh ban đầu không có ở log thì không coi đây là một sự đảo dấu trên cùng đại lượng. Không suy rộng đến mAP khi chưa can thiệp. Không xóa hay biến đổi ảnh.
