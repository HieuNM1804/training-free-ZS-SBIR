# Ảnh–text · Training-free ZS-SBIR

Nhánh `research/image-text` phát triển từ `research/side-fp49-b1-z`. [Mã B1](image-text/P08/experiments/one_sketch/b1.py) · [Mã Z](image-text/P08/experiments/ext1_pair_replay/role_zsingle.py) · [Nhật ký đến P1052](image-text/tien-do-80.md)

## P891–P1052 · Kiểm chứng cơ chế

[P1052](image-text/P1052/README.md) chấm [37 cấu hình](image-text/P1052/scores.csv) trên hai tập Sketchy. P376 đạt 76,44 / 75,32. [Bootstrap theo lớp](image-text/P1052/effects.csv) · [Nhóm hạng](image-text/P1052/groups.csv) · [P1032–P1051](image-text/P1032/README.md) · [SHA-256 của 1.389 tệp](image-text/P891-P1052-sha256.json).

Sau mỗi lần chạy nghiên cứu ảnh–text, kiểm tra rồi commit và push lên `research/image-text` trong `image-text/`. Lưu mã, cấu hình, seed, kết quả từng truy vấn, báo cáo và checksum, kể cả đối chứng, thí nghiệm âm và lần chạy dở có bằng chứng. Ghi rõ trạng thái và cập nhật `tien-do-80.md`. Kiểm tra SHA trên origin sau khi push. Không chờ đạt ngưỡng mAP. Không đưa khóa, dữ liệu gốc, trọng số hay cache vào Git.

## P575–P890 · Thí nghiệm và phân tích lỗi

- [Nhật ký thí nghiệm](image-text/tien-do-80.md) ghi cả giả thuyết bị bác bỏ. Một thư mục có thể chứa nhiều mã thí nghiệm liên tiếp.
- [P575–P612](image-text/ABD-P575-P612.md) tách các phép thử A, B và D. [P673–P712](image-text/bao-cao-P673-P712.md) kiểm tra mối liên hệ giữa nhận diện từ và truy hồi.
- [Đối chiếu Z và P376](image-text/doi-chieu-Z-P376/paired.csv) và [12 cấu hình P865](image-text/P865/README.md) dùng hai tập phát triển. N49 ở sketch và F49 ở photo đạt 77,17 / 74,15 với `photo of the` và β = 100, đạt 76,44 / 75,32 với `drawing of a` và β = 90. Mục tiêu 80 mAP trên cả hai tập vẫn còn mở.
- [P887–P889](image-text/P887/README.md) và [P890](image-text/P890/README.md) phân tích hậu kiểm trên 83 lớp tham chiếu D. Hai cột tương ứng với hai nửa lớp chẵn và lẻ.
- [SHA-256](image-text/P575-P890-sha256.json) cho 2.431 tệp của đợt P575–P890, gồm các thư mục thí nghiệm, hai báo cáo và phần đối chiếu Z với P376. Đường dẫn tính từ `image-text/`.

## Sketchy Ext-1 · 14.179 sketch, mAP@all

| Hệ | Gốc | Đổi prompt thành short/plain | Fixed-prefix giữ CLS |
|---|---:|---:|---:|
| B1 · 601 tên | 68,803 | 70,609 | 70,017 |
| Z · 32.875 token | 75,101 | 75,747 | 76,721 |

Hai cột can thiệp đo riêng. [P08](image-text/P08/full08/README.md) và [48 cấu hình](image-text/P08/full08/fixed.csv) còn lưu đối chứng lịch sử `z` dùng hai từ điển, nằm ngoài giao thức hiện tại. [FP49](image-text/FP49/README.md) dùng một từ điển cho mỗi hệ.

## Đối chứng cả hai split phát triển

Ext-1 dùng mAP@all và Ext-2 dùng mAP@200. [DD](image-text/P249/README.md) đạt 76,25 / 74,53. [P376](image-text/P376/README.md) giữ photo DD, đổi query sketch trên 49 patch và đạt 76,44 / 75,32. Cả hai khoảng tin cậy của chênh lệch đều chứa 0.

- [Dot và cosine](image-text/P219/README.md), [lỗi sketch và photo](image-text/P235/README.md), [top-k, nhiệt độ, trọng số](image-text/P237/README.md), [từ điển](image-text/P253/README.md).
- Caption trên mẫu ở [P285](image-text/P285/README.md), [P286](image-text/P286/README.md), [P287](image-text/P287/README.md). Các phép dùng nhãn ở [P288](image-text/P288/README.md) và [P296](image-text/P296/README.md) chỉ để chẩn đoán.
- [P554](image-text/P554/README.md) và [đối chứng P555](image-text/P555/README.md) dùng 40 sketch mỗi lớp.

Chạy `python image-text/verify_scores.py` với NumPy để đối chiếu P08 và FP49 từ AP đã lưu. Các lượt trích xuất gốc cần dữ liệu và checkpoint riêng. Tệp bổ sung có [SHA-256](image-text/additional-sha256.json). Một số liên kết cũ trong ghi chép thí nghiệm trỏ về workspace riêng.


## Kiểm chứng hai phía và hàm điểm

Cho phép thay sketch, photo hoặc cả hai và chấm trực tiếp từng cặp. DD và dot là đối chứng. Top 32 chỉ để chẩn đoán. Mục tiêu là cùng một cấu hình đạt ít nhất 80 trên từng split Sketchy.

- [P557](image-text/P557/README.md) đo riêng tác động của hai phía.
- [P558](image-text/P558/README.md) đạt 76,11 / 73,60 trên mẫu, thấp hơn DD. [P562](image-text/P562/README.md) phân tích mức giảm.
- [P564](image-text/P564/README.md) đo tương tác khi dùng đáp án thật. Chỉ dùng kết quả để chẩn đoán.
- [P565](image-text/P565/README.md) tách phần điểm do cả hai phía cùng tăng xác suất của tên thật. Chỉ hậu kiểm có nhãn.
- [P567](image-text/P567/README.md) đo riêng hai phía. [P570](image-text/P570/README.md) tách ảnh hưởng của mốc cắt và mẫu số AP.
- [P573](image-text/P573/README.md) đo đóng góp khi từ đứng đầu của hai ảnh khác nhau.
