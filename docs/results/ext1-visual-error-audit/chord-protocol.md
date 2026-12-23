# Thay đổi hướng trên từng cặp sketch và ảnh nguồn

[Chẩn đoán ban đầu](origins-protocol.md) chia phần đọc đều U thành bảy nguồn. Không nhóm nào đồng thời vượt hai kiểm tra đã đặt ra. Không dùng phép đo mới để chọn lại nhóm cần xóa. Ở đây kiểm tra độ nhạy của kết luận mô tả khi thay đổi cách phân bổ tín hiệu. Giữ thêm S, H của [phân tích đầu đọc](readout.md) để tổng vector khớp toàn bộ embedding. Chỉ dùng cặp sketch–photo nguồn sau khi xếp hạng, không dùng cặp đó để biến đổi embedding.

Gọi q,y là hai vector đơn vị, $m=(q+y)/\|q+y\|$. Với $d_j=q_j-y_j$ là thay đổi của thành phần j, tách

$$
d_j^\perp=d_j-m(m^\top d_j),\quad \sum_j d_j^\perp=q-y .
$$

Đẳng thức thứ hai đúng do $(q+y)^\top(q-y)=0$. Phần song song với m thay đổi độ dài ở điểm giữa. Nó bằng 0 khi cộng toàn bộ các thành phần. Đo riêng $d_j^\top t$ và $(d_j^\perp)^\top t$ với t lần lượt là tương phản ảnh đúng lớp khác nguồn trừ sai lớp, và tương phản sai trừ đúng trên các cặp đảo theo đúng trọng số mất AP. Tách đối xứng này có thể khác với cách phân bổ khi lấy tâm lớp. Đơn vị đo là cosine có trọng số. Không coi là điểm AP có thể phục hồi.

Phân rã tuyến tính theo giá trị và attention gốc chỉ tại bước chẩn đoán. Không có phương pháp hoặc siêu tham số nào được chọn theo phép đo này. Đối chiếu tổng với [bảng khoảng cách](gap-margins.csv). Báo cáo 95% theo 5.000 mẫu bootstrap cụm lớp, seed 42, giữ đủ gallery và mọi bản trùng. Chỉ diễn giải kiểm tra thăm dò.
