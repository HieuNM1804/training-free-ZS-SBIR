# Xác suất một từ có phân biệt được vùng nét nào đã bị xóa?

[Can thiệp 442.467 lần](STROKE_WITNESS_RESULTS.md) cho thấy chọn theo ô mực mạnh nhất không ổn định. Trong các thước đo đã xét, độ lệch chuẩn của thay đổi logit có độ chính xác có trọng số 68,58% / 56,48%, khoảng tin cậy Ext-2 chứa 50. Một cặp chỉ có dư địa 0,063 / 0,182 điểm. Kiểm tra một giả thuyết trên toàn bộ từ. Chốt trước khi chấm.

## Giả thuyết và điểm

Với mỗi từ, phần tăng giảm chung khi xóa một lượng nhỏ thông tin có thể phản ánh CLIP phản ứng với ảnh thiếu nét. Nếu từ đó phụ thuộc vào nét ở vùng cụ thể, xác suất từ phải phân biệt được *vùng nào* bị xóa. Lấy hai vùng mực i,j độc lập đều trong cùng sketch. Đo RMS của log tỷ số xác suất từ giữa hai ảnh bị xóa. Sau chia cho √2, đó là độ lệch chuẩn tổng thể s(w) của log zᵢ(w), zᵢ là phân bố Q sau xóa. Đặt r(w) tỷ lệ q(w) s(w), q từ sketch nguyên. Khi không phân biệt được vị trí hoặc chỉ có một vùng, trả về q. Dùng r·p với p là phân bố B của đúng một photo. Không dùng bản tô trong phương pháp. Hệ số 90, từ vựng và checkpoint P376. Một thước đo duy nhất, không dò tham số.

## Kiểm định và loại

- So P376, FP cosine, FP sketch qua từ với B, trung bình phân bố của mọi bản xóa và của [hai bản gốc và tô](SKETCH_CLOSURE_RESULTS.md).
- Dùng độ lệch chuẩn logit thô thay log xác suất để tách tác dụng mẫu số, RMS thay đổi so ảnh gốc không tách phần chung, q nhân độ lệch chuẩn bị tráo theo ID seed 42, q nhân trọng số xếp lại theo thứ tự q giữ nguyên đa tập trọng số. Lật dấu ưu tiên bằng lấy nghịch đảo chỉ khi s dương, không thêm hằng số vào s. Đảo vị trí xóa trong cùng sketch phải giữ nguyên s.
- Thất bại nếu không tăng ổn định so P376 hoặc kém trung bình bản xóa, không có ưu thế so gán lại theo thứ tự gốc, hoặc không cạnh tranh với hai bản ở chi phí thấp hơn. So nhóm FP mạnh nhưng P376 trắng và chiều ngược, P@K, trắng, hạng đầu và độ sâu. Không chọn cấu hình phụ làm phương pháp sau khi xem dữ liệu.
- Kiểm tra tính độc lập ở khâu lập chỉ mục, thêm, bớt, nhân đôi, đảo lô cả hai bên và chèn ảnh đứng đầu, chạy từ pixel. Sai số điểm tuyệt đối dưới 2 × 10⁻⁴. Đối chiếu KD-SBIR, giữ mọi ảnh trùng, bootstrap lớp 10.000 lần seed 42, A100. Không dùng nhãn trước chấm, không dùng TU-Berlin. Báo cả trường hợp âm.
