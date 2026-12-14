# Có thể dùng bố cục để xác nhận ảnh mẫu mà ít đổi thứ tự các photo khác không?

[Phép thay hạng trước đó](../patch-relation-geometry/README.md) cho thấy đưa một ảnh mẫu lên cao có lợi cho mAP rất ít nếu thứ tự các photo khác bị xáo trộn. Ở đây dùng thứ hạng của **một cặp** so với 4.096 mốc cố định để hỏi khi nào hai bố cục giống nhau một cách bất thường. Phương án tốt nhất theo mAP của pilot hạn chế mất mAP xuống 0,005 / 0,011 điểm trên hai split đầy đủ. Đổi lại, mức tăng tỷ lệ tìm đúng ảnh mẫu trong top 10 toàn gallery còn 1,39 / 1,52 điểm phần trăm.

## Phân bố thực tế bác bỏ một phần giả định

Cho q là sketch, g là photo đang xét. Gọi r là số photo seen cố định có cosine cấu trúc với q lớn hơn hoặc bằng cosine của g. Cấu trúc là khoảng cách giữa các patch block 8 sau khi bỏ thành phần cộng từng vị trí và thành phần lặp cùng độ dời. Không dùng điểm của ảnh test khác để tính r. Tính riêng r cho mỗi dòng, kể cả ảnh trùng. Khi có điểm bằng nhau, quy tắc xếp mốc lên trước làm giảm lợi thế của g.

| Loại cặp | Tỷ lệ r = 0 trên Ext-1 / Ext-2 | Số cặp r = 0 trên Ext-1 / Ext-2 |
|---|---:|---:|
| Ảnh mẫu | 2,349% / 3,159% | 333 / 401 |
| Các photo cùng lớp còn lại | 0,122% / 0,150% | 11.810 / 11.453 |
| Sai lớp | 0,0367% / 0,0506% | 85.458 / 76.802 |

Nếu điểm của một ảnh sai và N mốc có phân bố liên tục và trao đổi được, mỗi hạng có xác suất 1/(N+1), khoảng 0,0244% cho N = 4.096. Tần suất quan sát trên ảnh sai cao hơn mức này 1,50 / 2,07 lần. Trung bình có 6,03 / 6,05 ảnh sai trên một truy vấn vượt mọi mốc. Vì vậy r = 0 không chứng nhận cặp đúng. Phép so giữa ảnh test và mốc seen có dịch chuyển phân bố. Mọi phân tích có nhãn diễn ra sau khi tính r. [Ext-1](results/diagnose-sketchy_1.json) · [Ext-2](results/diagnose-sketchy_2.json)

## Giả thuyết cho một ảnh cụ thể trong một lớp

Giả sử phân bố điểm thông thường có hàm tích lũy F, còn ảnh cụ thể được vẽ có hàm tích lũy Fᵐ với m ≥ 1. Đây là dạng đối thuyết Lehmann. Khi m nguyên, Fᵐ là phân bố điểm cao nhất của m lần lấy mẫu độc lập. Cách tính dựa trên xác suất hạng của [thống kê thứ tự](https://arxiv.org/html/2506.01914v1), không khớp F trên gallery. [Querybank Normalisation](https://arxiv.org/pdf/2112.12777) dùng nhiều truy vấn để nhận ra ứng viên hấp dẫn nhiều truy vấn. Ở đây mỗi sketch tạo một phân bố điểm tham chiếu trên cùng bộ photo seen, rồi xét một photo độc lập so với phân bố đó.

Theo giả định trên, u = F(score) có mật độ m u^(m−1) trên (0,1). Điều kiện theo u, r có phân bố nhị thức với N lần thử và xác suất 1−u. Tích phân cho

~~~text
pₘ(r) = C(N,r) m Beta(N + m − r, r + 1)
pₘ(0) = m/(N+m)
pₘ(r+1)/pₘ(r) = (N−r)/(N+m−r−1)
~~~

Giả sử trong lớp có tỷ lệ 1/m ứng viên mang thông tin cấu trúc của vật thể cụ thể. Tỷ số giữa xác suất hạng dưới mô hình hỗn hợp và mô hình đều là Hₘ(r) = 1 + ((N+1)pₘ(r) − 1)/m. H có kỳ vọng 1 dưới phân bố đều và H₁ luôn bằng 1. Gán cùng m cho độ cực trị và tỷ lệ ảnh mẫu là giả thuyết mô hình, chưa được dữ liệu xác nhận. Không coi H là xác suất hậu nghiệm đã hiệu chỉnh của một cặp đúng. Với điểm nền âm, phép nhân H tác động ngược chiều so với điểm dương.

Thử nghiệm chính ban đầu cho mỗi từ w một giá trị m(w) bằng 1 cộng tổng xác suất từ trên 4.096 photo seen. Dùng 601 từ và softmax CLIP có sẵn. Thay mỗi tích xác suất từ q(w)g(w) bằng q(w)g(w)Hₘ₍w₎(r) trước khi cộng qua w. Trung vị m(w) là 2,88, lớn nhất 111,98. Đối chứng cùng mức trung bình dùng m = 1 + 4096/601. Đối chứng tráo từ dịch vòng 301 vị trí của vector m. Đối chứng cực trị dùng m = N cho mọi từ, do đó không phụ thuộc vào từ. Ở r = 0, Hₙ bằng 1,5 − 1/(2N) rồi nhanh chóng tiến về 1 − 1/N khi r tăng. N được xác định bởi bộ mốc cũ. Không quét tham số.

[Phân bố hạng](../../../tf_sbir/structural_rank_evidence.py) · [Tích phân theo từ](../../../tf_sbir/conditional_structural_rank.py) · [Kiểm tra tính trực tiếp](../../../tests/test_conditional_structural_rank.py) · [Vét cạn hoán vị hai nhóm](../../../tests/test_structural_rank_evidence.py)

## Pilot với 32 sketch mỗi lớp

| Cấu hình trên nền cục bộ | mAP Ext-1 / Ext-2 | Số ảnh mẫu đúng trong top 10 toàn gallery |
|---|---:|---:|
| Điểm nền | 76,541 / 75,905 | 16 / 16 |
| Hệ số Gaussian trước đó | 76,328 / 75,657 | 64 / 51 |
| m riêng theo từ | 75,755 / 75,436 | 54 / 48 |
| Tráo m giữa các từ | 75,740 / 75,629 | 51 / 37 |
| m bằng trung bình | 75,947 / 75,192 | 75 / 54 |
| m riêng, tráo lưới | 75,906 / 75,594 | 52 / 48 |
| m riêng, CKA | 75,968 / 75,662 | 55 / 50 |
| m = N | 76,533 / 75,890 | 30 / 29 |

Thay m đúng từ bằng m tráo cho chênh lệch mAP của hướng đúng trừ hướng tráo là +0,015 [−0,101, 0,137] / −0,193 [−0,638, 0,251]. Chưa có bằng chứng về giá trị của liên hệ với từ. Đối chứng m = N có mAP trung bình cao nhất trong các thay đổi và tăng số truy vấn tìm được ảnh mẫu, nên được dùng để kiểm tra tiếp trên hai split đầy đủ. Đây là lựa chọn sau khi xem pilot. [Ext-1](results/pilot-sketchy_1.json) · [Ext-2](results/pilot-sketchy_2.json)

## Chấm trên toàn bộ gallery và truy vấn Sketchy

| Cấu hình | mAP Ext-1 / Ext-2 | Ảnh mẫu đúng ở hạng 1 (%) | Top 10 toàn gallery (%) | Trượt hoàn toàn theo lớp |
|---|---:|---:|---:|---:|
| Nền cục bộ | 76,348 / 75,121 | 0,30 / 0,26 | 2,74 / 3,44 | 1.151 / 726 |
| Gaussian trên mọi cặp | 76,140 / 75,090 | 1,35 / 1,16 | 7,52 / 7,81 | 1.087 / 660 |
| m = N, tráo lưới | 76,341 / 75,098 | 0,70 / 0,73 | 3,93 / 4,85 | 1.146 / 722 |
| m = N, CKA | 76,341 / 75,103 | 0,75 / 0,79 | 4,01 / 4,82 | 1.145 / 722 |
| m = N, quan hệ đúng lưới | 76,343 / 75,110 | 0,78 / 0,87 | 4,13 / 4,96 | 1.145 / 723 |

So với nền, thay đổi mAP là −0,005 [−0,010, −0,001] / −0,011 [−0,032, 0,013] điểm. Tỷ lệ tìm đúng ảnh mẫu trong top 10 toàn gallery tăng 1,39 [0,96, 1,86] / 1,52 [0,95, 2,13] điểm phần trăm. So với Gaussian, mức mất do đổi thứ tự ngoài ảnh mẫu giảm từ 0,2095 / 0,0401 xuống 0,0051 / 0,0136 điểm. Tỷ lệ tìm lại ảnh mẫu cũng giảm 3,39 / 2,84 điểm phần trăm. So với CKA có cùng quy tắc hạng, lợi thế top 10 chỉ 0,13 [0,00, 0,25] / 0,14 [−0,05, 0,34] điểm phần trăm. Kết quả phù hợp với sự đánh đổi giữa hai mục tiêu. Chưa có lợi thế mAP để chuyển sang TU.

Hai T4, OpenAI CLIP ViT-B/32, cùng mốc seen, k và β đã khóa. Cả hai gallery giữ đủ 17.100 / 12.552 photo và 14.179 / 12.694 truy vấn. Một mốc trùng byte với một photo test theo kiểm toán cũ được giữ nguyên. Nguồn đã ghi ở [tệp mốc](results/reference.json). Dùng KD-SBIR theo lô, đối chiếu 64 dòng mỗi 4.096 với hàm chấm từng truy vấn. Trạng thái hạng của ảnh mẫu dùng thứ hạng trung bình khi hòa. Các khoảng 95% ghép cặp theo lớp qua 5.000 lần, seed 42. Một lượt ban đầu nhầm kích thước lô cuối chưa ghi kết quả. Commit 19852c9 đã giới hạn hàng truy vấn, kiểm tra kích thước và chạy lại đủ hai split.

[Chẩn đoán](../../../experiments/structural_rank_evidence/diagnose.py) · [Pilot](../../../experiments/structural_rank_evidence/study.py) · [Thí nghiệm đầy đủ](../../../experiments/structural_rank_evidence/full.py) · [Ext-1](results/sparse-sketchy_1.json) · [Ext-2](results/sparse-sketchy_2.json)

~~~powershell
python -m experiments.structural_rank_evidence.verify
python -m pytest tests/test_structural_rank_evidence.py tests/test_conditional_structural_rank.py -q
~~~
