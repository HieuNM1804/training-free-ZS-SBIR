# CLIP có tìm được một tên giúp xếp hạng ảnh không?

22/12/2026 · `research/b1-single-name-explanation` · Nền `4922e206` · Ext‑1 phát triển · [Đăng ký phân rã](role_b1atoms-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_b1atoms.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1atoms_report.py) · [Bảng](role_b1atoms.txt) · [Dữ liệu](role_b1atoms.npz) · [Đăng ký thứ hạng](role_b1access-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_b1access.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1access_report.py) · [Bảng](role_b1access.txt) · [Dữ liệu](role_b1access.npz).

**Chọn một tên dựa vào bản vẽ là điểm yếu lớn của cả B1 lẫn W₀.** Nhưng ép truy vấn về một tên còn tạo ra giới hạn riêng. Có 3.234/14.179 sketch ở B1 và 3.101/14.179 ở W₀ đạt AP cao hơn mọi tên riêng lẻ trên cùng gallery. Các con số này xét từng truy vấn. Ở mức trung bình lớp, cả 25 lớp đều có ít nhất một tên xếp hạng tốt hơn truy vấn trung bình, với cả hai đầu đọc.

## Một tên và toàn bộ phân bố

Khóa CLIP B/32 và 601 tên ở B1. Chấm cả 601 vector một tên trước khi gán nhãn, giữ toàn bộ 17.100 photo gồm bản trùng. Với mỗi lớp c, aᵢ là AP của tên i. Gọi H là AP của tên đầu mà sketch chọn, E = Σᵢ pᵢaᵢ là kỳ vọng AP nếu rút một tên theo phân bố của sketch, U = maxᵢ aᵢ là kết quả khi biết lớp và được chọn tên trên cùng gallery. D là AP của truy vấn dùng p đầy đủ. Bảng lấy trung bình truy vấn, đơn vị điểm mAP@all.

| Sketch | Đọc photo | E | H | D | U có nhãn | D−H [CI95] |
|---|---|---:|---:|---:|---:|---:|
| B1 |B1|25,106|58,398|68,803|93,412|+10,405 [7,356, 13,948]|
| B1 |W₀|24,779|59,043|71,810|95,763|+12,767 [7,051, 18,479]|
| W₀ |B1|44,967|59,692|68,951|93,412|+9,258 [7,124, 11,843]|
| W₀ |W₀|45,165|60,839|74,587|95,763|+13,749 [9,830, 17,835]|

U là giới hạn cho việc chọn một tên trên đúng bộ đọc và gallery này, có thể chọn từ liên quan đến bối cảnh hoặc liên hệ tình cờ. Ví dụ, với cả hai bộ đọc, tên “oven” xếp ảnh lớp “volcano” tốt nhất trong 601 tên, dù hai từ khác nghĩa. Chưa biết liên hệ thị giác cụ thể. U không đo khả năng gọi đúng tên và không dùng để chọn từ trong hệ thống. Mọi CI ở đây ghép cặp 25 lớp, 5.000 lần seed 42 và cố định gallery.

## Nhiều tên tác động đến thứ hạng như thế nào?

Tách [tương tác giữa thứ tự sketch và dãy đáp ứng photo](role_b1spectrum.md) bằng D=E+(D−E) và D=H+(D−H). Phép lấy sai phân và trung bình qua thứ tự thay là tuyến tính trên bảng AP.

| Đại lượng | Tương tác @all | Tương tác @200 |
|---|---:|---:|
| D |+1,929 [0,943, 3,057]|+1,375 [0,446, 2,414]|
| E |−0,090 [−0,290, 0,112]|−0,071 [−0,264, 0,119]|
| D−E |+2,019 [1,072, 3,103]|+1,446 [0,559, 2,451]|
| H |+0,228 [−0,541, 1,304]|−0,056 [−0,760, 0,630]|
| D−H |+1,700 [0,325, 3,127]|+1,431 [0,338, 2,670]|

Cả hai phần chênh so với một tên đều có CI dương. Chưa đủ để khẳng định phần chênh chi phối theo tiêu chí đã đăng ký. So sánh trực tiếp (D−H)−H cho tương tác +1,472 [−0,796, 3,463] ở @all và +1,488 [−0,064, 3,235] ở @200. Chênh D−E còn bao gồm độ phân tán khác nhau của hai p. Không quy thành lợi ích thuần của các từ đồng nghĩa.

## Nếu biết chọn tên có ích nhất trong k tên đầu

Đường cong này chỉ dùng để chẩn đoán. Duyệt đủ k=1…601 trên thứ tự có sẵn. B1 suy luận với k=601, β=30 như cũ. Photo nguồn làm đối chứng thay cho ảnh đầu vào, giữ nguyên B1. W₀ dùng D cho sketch, F cho photo. Từng cột là mAP@all khi biết đáp án để chọn một tên.

| Đầu vào | 1 | 2 | 4 | 8 | 16 | 601 |
|---|---:|---:|---:|---:|---:|---:|
| B1 sketch |58,398|65,670|72,005|77,322|81,689|93,412|
| B1 photo |81,188|85,621|88,414|90,357|91,815|93,412|
| W₀ sketch |60,839|68,197|74,781|80,114|84,611|95,763|
| W₀ photo |84,132|88,420|91,157|93,185|94,583|95,763|

Đặt A(k) là AP cao nhất đến vị trí k. Đại lượng R ở bảng này là diện tích thiếu hụt Σₖ[U−A(k)] log(1+1/k) / log(601) cho k từ 1 đến 600. Ở B1, đổi sketch sang photo cùng nguồn giảm R 9,692 [7,408, 12,182] ở @all và 8,936 [6,800, 11,268] ở @200. Ở W₀, đổi ảnh trung bình qua hai câu giảm R 9,585 [7,279, 12,139] và 8,679 [6,635, 11,010]. Hai đầu đọc đều dương ở 25/25 lớp. Thay câu D sang F trung bình qua hai loại ảnh giảm 0,123 [−0,711, 1,014] và 0,042 [−0,678, 0,816]. Kết luận giữ khi cân đều từng nguồn. Đại lượng này chỉ đo khả năng tiếp cận một tên có ích. Tác dụng đổi câu trên truy vấn đầy đủ có thể khác.

Ở B1, kể cả chọn tốt nhất trong bốn tên đầu với nhãn, trung bình chỉ đạt 72,005. Với W₀ là 74,781. Giới hạn này thấp hơn mốc sàng lọc 76,168 trên Ext‑1. Dừng hướng buộc chọn một trong bốn tên đầu với cùng bộ đọc. Không suy rộng tới việc giữ phân bố. Photo nguồn có mặt trong gallery nên cần [tách nửa theo nguồn](role_b1paired-plan.md).
