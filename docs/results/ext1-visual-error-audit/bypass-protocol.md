# Giữ phép biến đổi từng token, bỏ một bước trộn token

Ứng viên 16. Chỉ thay một nhánh residual ở block 11 khi trích xuất đặc trưng. Không thay trọng số, thêm lượt ViT, huấn luyện, ghép nhánh, sửa điểm hay dùng ảnh khác. Dùng OpenAI CLIP ViT-B/32, cùng bộ đọc fixed-prefix 49 patch và cosine. Giữ 14.179 sketch, 17.100 photo gồm cả ảnh trùng trên Sketchy Ext‑1.

**Nguồn gốc.** [Stochastic Depth, ECCV 2016](https://arxiv.org/abs/1603.09382) dùng đường đồng nhất khi bỏ qua một biến đổi residual. [What Matters in Transformers?](https://arxiv.org/abs/2406.15786) tách attention, MLP và cả block trong nghiên cứu rút gọn Transformer. Bypass tự nó có tiền lệ. Ở đây thực hiện đúng phép bỏ nhánh tại một vị trí cố định, không lấy mẫu stochastic depth, không dùng thước đo dư thừa từ dữ liệu để chọn một danh sách tầng và không tái lập huấn luyện của bài gốc.

**Lý do chọn.** Hướng chẩn đoán được chọn trên Ext‑1. Trong [ba bước đã nêu trước](preference-path-protocol.md), chỉ attention 11 đồng thời tăng phần lệch riêng theo lớp trên cặp sai và giảm biên phân biệt lớp của sketch khi gallery cố định. MLP 11 tăng biên ở cùng phép đo. Thay đổi này kiểm tra xem phần làm giảm biên có thực sự hại truy hồi sau khi qua MLP hay không. Nếu attention chuẩn bị thông tin cần thiết cho MLP, quan sát giữa block có thể cho kết luận sai. Mức tăng lệch riêng theo lớp là tổng hai miền, trong khi giảm biên được đo khi thay sketch. Chọn cùng một đường truyền ở hai miền để giữ tương tác giữa hai biểu diễn. Đối chứng riêng từng phía có vai trò tách tác động.

$$
T_i=X+i\,\mathrm{Attn}_{11}(\mathrm{LN}_1 X),\qquad i\in\{0,1\}\\
U_{ij}=T_i+j\,\mathrm{MLP}_{11}(\mathrm{LN}_2 T_i),\qquad j\in\{0,1\}\\
f_{ij}(x)=F_{\mathrm{fixed}}(U_{ij}[1:]).
$$

X là trạng thái ở cuối block 10. Phép tính ứng viên 01 chỉ cần MLP 11 và nhánh residual. Khi kiểm tra, bốn đầu ra được lấy từ cùng một dòng biểu diễn X. Các trạng thái 00, 10 và 11 phải khớp [bản ghi trạng thái trước](trajectory.md) theo từng truy vấn. 01 cần kiểm tra truyền riêng từng ảnh và tính lại MLP trên riêng các patch phải khớp. Không cộng các đầu ra này.

- **Ứng viên duy nhất** là 01 cho cả hai miền. Đối chứng 11 là baseline đủ block, 00 bỏ nguyên block, 10 chỉ chạy attention. Chấm thêm 01 ở sketch và 11 ở photo, rồi đảo chiều. Đo thay đổi khi bỏ attention có và không có MLP. Báo tương tác giữa hai phép bỏ nhánh. Ghi cả P@100 và tỷ lệ tìm đúng nguồn trong top 10.
- Bootstrap ghép cặp theo 25 lớp 5.000 lần, seed 42. Chỉ giữ 01 nếu đạt ít nhất 71,39 mAP và cận dưới 95% dương so với 11, mốc lịch sử 69,389 và 00. B1 chỉ so sau chấm. Nếu trượt thì dừng, không chuyển sang dò tầng hay trọng số residual. Đây là phép kiểm tra nhân quả trong mô hình đóng băng tại block đã chọn trên tập phát triển.
