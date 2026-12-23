# Một tên chung ở bốn tích có giải thích mất khả năng ghép ảnh?

18/12/2026 · Ext‑1 phát triển · chẩn đoán trên research/distinct-latent-events tại e04f01ef · Tesla T4. [Ghép log](code_inverse.txt) giảm 9,401 điểm phần trăm so với CLS. Với mỗi cặp nguồn i, j cùng lớp, và hai bản vẽ tương ứng q, r, xét bốn tích K(q,i), K(q,j), K(r,i), K(r,j). Tách theo việc cả bốn tích có cùng ID đóng góp lớn nhất hay không và liệu ID đó chiếm trên nửa trong cả bốn. Không dùng ngưỡng trong thuật toán.

Nếu cùng ID a, gọi ρ là tỷ lệ đóng góp của a trong từng tích. Khi lấy biên log K(q,i) + log K(r,j) − log K(q,j) − log K(r,i), các số hạng log z_x(a) của từng ảnh triệt tiêu. Mọi quyết định do biên của −log ρ, tức quan hệ của các từ còn lại với a. Kiểm tra đẳng thức bằng số học double. Không đồng nhất việc biên nhỏ với quyết định sai.

Đối chứng gồm (1) cosine CLS gốc, (2) ánh xạ log đã bỏ prior rồi trừ trung bình theo từng chiều từ, dùng tích vô hướng không chuẩn hóa để không thêm chuẩn từng ảnh, (3) tương tự với trung bình có trọng số μ thay vì đồng đều, (4) biên log K thật. Đối chứng 3 bằng dấu hệ số bậc hai của biên khi xét họ exp(t L) tại t=0. Thật vậy, hằng số và bậc một đều triệt tiêu, còn lại covariance theo μ giữa hai hiệu logit. Chưa chọn hệ số t nào khác. Nếu (3) mạnh hơn (4) qua CI dương thì sự phụ thuộc vào ảnh của trọng số trong log tổng mũ có thể gây giảm phân biệt instance.

Tính mọi cặp bản vẽ từ 2.500 nguồn, cân đều cặp nguồn. Bootstrap theo 25 lớp 5.000 mẫu seed 42. Chỉ nói nhóm cùng ID chiếm phần lớn suy giảm từ CLS sang (4) khi đóng góp vượt nửa qua CI. Để tránh lẫn khác biệt lớp, so chênh xác suất hỏng của hai nhóm trong mỗi lớp rồi cân bằng khối lượng chung. ID và nguồn chỉ dùng sau khi trích xuất. Không dùng kết quả ghép hai sketch cho retrieval.
