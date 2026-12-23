# CLS có giải thích phần attention ưu tiên một số nguồn?

Phân tích tiếp của [phép tách U, G, R](broadcast-protocol.md). Đặt sau khi thấy thống kê attention và xác nhận hai mốc đầu, trước khi biết đóng góp G và điểm của các can thiệp tách CLS. Ở cả hai miền, CLS chiếm xấp xỉ 40% khối lượng. Trung bình chỉ khoảng 6 nguồn hiệu dụng khi tính cả CLS. Khi điều kiện hóa trên các patch còn 26–30 nguồn. Theo [Kobayashi và cộng sự, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.574/), độ lớn của thông điệp còn tùy vào vector được truyền. Trọng số cao chưa đủ để quy tác động lên AP.

## Phân rã lồng nhau

Ký hiệu nguồn 0 là CLS. Gọi $m$ là trung bình V trên 49 patch và p là attention trung bình của 49 đích, tính trong từng head. W ghép các head rồi chiếu tuyến tính.

$$
C=W\big((p_0-1/50)(V_0-m)\big)\\
P=W\big(\sum_{j>0}p_j(V_j-m)\big)\\
G=C+P.
$$

C là hiệu giữa ưu tiên CLS và dùng phần khối lượng vượt 1/50 chia đều cho các patch. P là hậu quả của phân phối không đều trong phần khối lượng còn lại cho các patch. Giữ U, R và đầu vào MLP như phép tách trước. C không phải toàn bộ ảnh hưởng của CLS lên mạng. Cũng không có giả định CLS mang ngữ nghĩa nền.

- Đo tỷ số chuẩn của C, P so với G, cosine giữa C và P cùng hình chiếu lên G. Kiểm tra đẳng thức ở đầu vào và ghi nhận triệt tiêu, nếu có.
- Tính tám cấu hình bổ sung trên mỗi miền, gồm U bật hoặc tắt, một trong C và P, R bật hoặc tắt. Cấu hình rỗng và đầy đủ của nhóm G lấy từ bản ghi gốc. So hai đầu mút khi trích xuất. Không đổi evaluator, hướng truy vấn hay thứ tự gallery. Chỉ dùng Ext‑1.
- Trong mỗi thứ tự của U, G, R dùng trung bình hai thứ tự thêm C và P ngay tại bước thêm G. Hai tác động phải cộng lại thành phân bổ Shapley của G ở từng truy vấn. Tính khoảng đồng thời Bonferroni cho sáu phép đo mAP gồm hai thành phần nhân ba so sánh, phía sketch, phía photo và chênh lệch sketch trừ photo. Bootstrap ghép theo 25 lớp, 50.000 lượt seed 42.
- Chỉ gọi thành phần có bằng chứng gây hại riêng cho photo khi khoảng phía photo hoàn toàn âm và khoảng chênh lệch hoàn toàn dương. Phép tách này không thay đổi tiêu chí của giả thuyết G. Không coi một cấu hình chẩn đoán là ứng viên để lựa chọn phương pháp.
