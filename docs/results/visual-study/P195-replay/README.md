# P195 · Kiểm tra lại trên toàn bộ 14.179 truy vấn

**Loại U9.** Ở nhóm 2.291 sketch khó, so A9, tỷ lệ ảnh nguồn thắng một photo khác cùng lớp tăng 8,607 điểm [4,042, 13,192]. Tín dụng AP của các ảnh đúng còn lại tăng 0,388 [−0,135, 1,057]. So Uperm, tỷ lệ sửa lỗi ngoài nguồn tăng 0,429 [−2,885, 4,430]. H1 và H4 đạt. H2 và H3 trượt. Tín hiệu về ảnh nguồn chưa đủ để thay đầu đọc 49 patch.

Trên Ext‑1, U9 đạt 5,522 mAP@all [4,883, 6,239], A9 đạt 4,863, FP đạt 69,159 và Psham đạt 70,353. U9 kém Psham 64,830 điểm, giảm ở cả 25 lớp. Sửa 4.842.707.233 cặp, làm hỏng 66.571.333.807 cặp, đưa 131.125 lượt dương vào top 200 và 2.103.936 ra. Bootstrap ghép 10.000 lần theo lớp, seed 42. [Bản khóa](plan.md) · [Điểm](metrics.csv) · [Kiểm định](decision.json) · [Đối chiếu](validation.json).

## Hai phiên Kaggle offline

Phiên cũ còn 13.800 sketch trong 138 tệp. Phiên mới lập lại toàn gallery 17.100 ảnh và chấm 579 sketch, gồm 200 trùng để kiểm tra. Khớp chính xác 21 trường ngoài thời gian. Giữ bản cũ ở vùng trùng, không đổi bộ chấm hay dữ liệu. Đối chiếu 5 mốc P115 khớp từng truy vấn. Không còn tệp toàn phần của kernel cũ.

Ở lượt bù, cả hai GPU đã ghi paired.npz rồi lỗi xuất JSON do lớp vắng trong đoạn cuối. Giữ bằng chứng lỗi. Đối chiếu từng trường cả 6 tệp với hai tệp NPZ và kiểm tra hữu hạn trên Kaggle, tổng hợp lại trên đủ 25 lớp. Khi đảo gallery, Uperm đổi 4 vị trí hòa trong top 512 ở mỗi lần thử tương ứng. Giữ nguyên KD. Chỉ dùng để chẩn đoán. Dùng recovery/launch.py --start, recovery/pull.py --watch, recovery/finish.py từ thư mục làm việc với các tệp P195 cũ. Kết quả 13.800 truy vấn lưu nguyên tại P195.
