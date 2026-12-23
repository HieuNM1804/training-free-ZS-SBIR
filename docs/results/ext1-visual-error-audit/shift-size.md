# Những lần sửa đúng có lặp lại trên nguồn khác cùng lớp?

**Có sự khác biệt rõ ở thành phần Z.** Khi đưa Z trở lại đường ghi của sketch ở block 11, trung bình trên 50 nguồn khác cùng lớp vượt ngưỡng cần thiết cho **97,19% chi phí sửa đúng**, so với **20,43% chi phí lỗi mới**. Trung bình của 23 lớp còn lại chỉ đạt 72,79% và 62,46%. Hai lần đo cùng dựa trên các cặp đã đổi thứ tự. Đây là mức bao phủ của một mốc phân tích có nhãn trên tập phát triển Ext‑1. Không thể lấy 97,19% làm điểm truy hồi.

[Giao thức trước phép đo](shift-size-protocol.md) · [Cách tái lập](reproduce-shift-size.md) · [Bảng chi phí](shift-size.csv) · [24 khoảng đồng thời](shift-size-intervals.csv) · [25 lớp](shift-size-class.csv)

## Cách đọc một trường hợp

Giả sử ở một sketch, photo đúng kém photo sai 0,03 đơn vị điểm trước khi thay đổi đặc trưng. Sau thay đổi, photo đúng hơn 0,02. Biên thật đã dịch 0,05. Nếu trên các nguồn còn lại cùng lớp, chính hai photo đó có biên dịch trung bình 0,04 thì giá trị 0,04 đủ vượt 0,03. Nếu trung bình từ các lớp không liên quan chỉ là 0,01 thì mốc này không đủ. Cặp thuộc nhóm chỉ L đủ. Đây là ví dụ minh họa, không phải số liệu của một truy vấn đã chọn.

G và L là trung bình của **mức thay đổi** biên giữa hai photo. G dùng 23 lớp ngoài hai lớp của cặp. L dùng 50 nguồn thuộc nửa còn lại cùng lớp với sketch. Cả hai lấy trung bình đều theo nguồn. Chỉ xét đảo hạng có điểm phân biệt được ở cả hai lần chấm. Quy tắc dùng dấu ngược lại khi phát sinh lỗi mới. Không đưa số trung bình vào mã hóa hoặc xếp hạng.

## Kết quả có trọng số chi phí AP

Các lần sửa đúng được cân theo chi phí cũ, các lỗi mới theo chi phí mới. Cùng một biến đổi chỉ ở sketch. Ký hiệu U = B + Z như trong [phép tách nguồn](broadcast-results.md). B tính từ các bias cố định. Z là phần còn lại của thông điệp đọc đều. Ở hai hàng đầu, photo giữ cách đọc đều U. Hai hàng sau giữ cách đọc gốc. MLP vẫn luôn nhận đầu vào gốc.

| Phép chuyển ở sketch | Sửa đúng, G | Sửa đúng, L | Lỗi mới, G | Lỗi mới, L |
|---|---:|---:|---:|---:|
| Trả phần dọc B vào U | 70,41% | 73,44% | 68,49% | 71,05% |
| Trả Z vào phép đọc đều | 80,49% | **96,83%** | 58,57% | **27,50%** |
| Trả Z khi giữ cách đọc gốc | 72,79% | **97,19%** | 62,46% | **20,43%** |
| Chỉ thêm hằng số B | 82,20% | 43,49% | 47,56% | 88,69% |

| Phép chuyển ở sketch | L trừ G ở sửa đúng, điểm % | L trừ G ở lỗi mới, điểm % |
|---|---:|---:|
| Trả phần dọc B vào U | +3,03 [−6,51, +10,98] | +2,56 [−5,68, +10,85] |
| Trả Z vào phép đọc đều | +16,34 [+12,31, +21,90] | −31,07 [−42,75, −20,11] |
| Trả Z khi giữ cách đọc gốc | +24,40 [+18,62, +31,79] | −42,04 [−55,00, −28,44] |
| Chỉ thêm hằng số B | −38,71 [−48,83, −29,26] | +41,13 [+31,37, +49,28] |

Khoảng 95% đồng thời cho 24 phép đo từ 50.000 bootstrap ghép theo lớp truy vấn với Bonferroni, seed 42. Giữ nguyên mốc tham chiếu đã tính khi lấy lại mẫu. Khoảng mô tả độ nhạy theo 25 lớp phát triển. Không coi hàng tỷ cặp là quan sát độc lập.

Nếu đếm đều từng cặp, ở hàng trả Z khi giữ cách đọc gốc, L vượt ngưỡng cho 97,38% cặp sửa đúng và 17,51% cặp mới sai. Tỷ lệ tương ứng có trọng số AP là 97,19% [95,74, 98,21] và 20,43% [13,75, 27,78]. Trong 19,274 điểm chi phí cặp sửa đúng không hòa, có 4,761 điểm chỉ L đủ lớn và 0,058 điểm chỉ G đủ lớn. Đây là chi phí gộp trước khi trừ lỗi mới và phần các cặp vẫn sai. Không cộng các điểm này vào mAP. [Bảng đối chiếu AP đầy đủ](flips-costs.csv).

## Ý nghĩa đối với thiết kế

- Thành phần Z có một dấu hiệu lặp lại giữa các nguồn cùng lớp. Khác biệt hiện diện với cả hai cách đọc. Ở chiều khôi phục này, phần lặp lại theo lớp thường đi đúng hướng trên các cặp đã sửa và hiếm khi đủ lớn để gây ra các lỗi mới.
- Với riêng phần dọc trục B, hai khoảng L trừ G đều chứa 0. Không có căn cứ dùng hệ số này làm tín hiệu nhận dạng lớp. Khi chỉ thêm đúng một hằng số trước đầu đọc, dấu của chênh lệch đảo lại. Một hiệu ứng lặp lại theo lớp vẫn có thể gây hại.
- Phép khôi phục Z bắt đầu từ đối chứng đã bị tắt một phần của CLIP. Kết quả không chứng minh có thể tăng thêm 5–7 mAP so với baseline nguyên vẹn. Cũng không xác định được trong một sketch duy nhất đâu là phần lặp lại. Mốc L đã biết nhãn thật. Trước khi thiết kế phép thay thế, cần kiểm tra một dấu hiệu tính riêng trên từng ảnh có dự báo được tác động của L hay không.
- Tất cả 14.179 truy vấn và 17.100 ảnh được giữ, kể cả ảnh trùng. Chỉ sau khi đã có điểm mới dùng nhãn và phân hoạch. Chưa đo tác động ở các cặp không đảo hạng. Không dùng L hay G làm phương pháp hoặc hạ ngưỡng 71,39.
