# P200 · Đọc từng vùng có lợi cho photo và gây hại cho sketch

**Loại Local.** Sketchy Ext‑1 là tập phát triển. Kaggle offline, 14.179 sketch, 17.100 photo, 25 lớp. Giữ bản trùng. Một lần đọc RGB mỗi ảnh, CLIP ViT‑B/32 đóng băng, một từ điển 32.875 token, cosine giữa hai vector. Xem plan.md và sources.md. Khác với FP, Route giữ residual CLS và MLP cuối. Global áp dụng căn phân bố chữ lên Route. Local giữ trung bình từng head trước phi tuyến, đọc phân bố tại mỗi vị trí rồi lấy căn sau khi gộp. Không chọn từ hay trọng số theo điểm.

| Nhánh | mAP@all | mAP@200 |
|---|---:|---:|
| CLIP | 30,161 | 42,341 |
| FP | 69,159 | 77,421 |
| Qproj | 70,186 | 78,325 |
| P01 | 70,326 | 78,678 |
| Psham | 70,353 | 78,495 |
| Global | 61,129 | 72,919 |
| Local | 63,502 | 74,259 |
| Perm | 58,591 | 71,719 |
| Origin | 60,574 | 73,110 |
| Logits | 53,433 | 68,237 |
| Visual | 60,495 | 71,693 |
| Sketch | 57,149 | 71,095 |
| Photo | 65,574 | 74,952 |
| Route | 59,186 | 73,837 |

## Phân tích bổ sung ghép theo lớp

| So sánh | Δ AP và CI 95% | Lớp tăng |
|---|---:|---:|
| global_text | +1,943 [-3,756, +7,326] | 17 |
| local_text | +3,007 [-1,629, +7,520] | 15 |
| local_visual | +1,309 [-0,369, +2,947] | 16 |
| local_semantic | +2,373 [+0,801, +3,898] | 18 |
| interaction | +1,064 [-1,219, +3,506] | 13 |
| sketch | -3,980 [-6,230, -2,033] | 4 |
| photo | +4,444 [+2,977, +6,097] | 24 |
| both_minus_sum | +1,908 [+1,198, +2,791] | 21 |
| global_vs_visual_control | -9,223 [-13,129, -5,435] | 8 |
| after_vs_before | +10,069 [+7,984, +12,338] | 24 |
| global_vs_local_logit | +7,696 [+5,433, +10,047] | 22 |
| photo_after_sketch | +6,353 [+4,398, +8,732] | 24 |
| sketch_after_photo | -2,072 [-3,811, -0,462] | 6 |
| photo_minus_sketch | +8,424 [+5,323, +12,059] | 22 |
| photo_vs_visual | -4,779 [-7,929, -1,771] | 9 |

19 lớp có đủ bốn dấu theo hai thứ tự can thiệp. Photo tăng cả khi sketch đọc toàn ảnh lẫn khi đọc từng vùng. Sketch giảm ở cả hai trạng thái photo. Đây là kết quả thăm dò trong cách đọc này. Chưa tách được độ phức tạp nền, mẫu chữ theo miền và độ tập trung xác suất. Xem factorial.json để biết hệ số từng phép trừ. Không dùng các tương phản bổ sung để thay tiêu chí giữ.

| So sánh | Δ AP ghép lớp | Cặp sửa | Cặp hỏng | Dương vào 200 | Dương ra 200 |
|---|---:|---:|---:|---:|---:|
| Local-CLIP | +33,341 [+26,208, +40,528] | 26085208106 | 7933112002 | 1390695 | 550053 |
| Local-FP | -5,657 [-9,317, -1,995] | 4320345622 | 9623566165 | 764098 | 888005 |
| Local-Psham | -6,851 [-10,278, -3,439] | 4028099452 | 9846326160 | 782254 | 937173 |
| Photo-Psham | -4,779 [-7,929, -1,771] | 3982001695 | 9472181089 | 773838 | 897308 |
| Local-Qproj | -6,684 [-10,420, -2,975] | 4266892721 | 9884804703 | 775018 | 926689 |
| Local-P01 | -6,824 [-10,436, -3,197] | 4258185520 | 9891567962 | 770966 | 932090 |
| Local-Global | +2,373 [+0,801, +3,898] | 8905389696 | 4176398145 | 614071 | 579193 |
| Local-Perm | +4,911 [+3,377, +6,580] | 6713224688 | 3382655200 | 571051 | 471568 |
| Local-Origin | +2,928 [+1,960, +3,903] | 3882375105 | 1399035052 | 288635 | 244051 |
| Local-Logits | +10,069 [+7,984, +12,338] | 12444536985 | 3932371378 | 749037 | 535850 |
| Local-Visual | +3,007 [-1,629, +7,520] | 9282652897 | 8868431986 | 867722 | 826116 |
| Local-Sketch | +6,353 [+4,398, +8,732] | 10532162658 | 3981726796 | 691293 | 593293 |
| Local-Photo | -2,072 [-3,811, -0,462] | 1915263044 | 2243310358 | 332940 | 364389 |
| Local-Route | +4,316 [-0,418, +8,934] | 12288785083 | 9217394826 | 873398 | 873514 |

Local hơn Global 2,373 điểm và thắng 18 lớp. Dương ở sau hạng 1.000 của Global có 8.724.627.329 cặp sửa và 3.375.048.566 cặp hỏng. Riêng top 200 tăng trung bình 2,46 ảnh đúng mỗi sketch, CI [−0,39, 5,25]. So FP, nếu bỏ hết trường hợp hòa, Local sửa 4.320.338.695 cặp và làm hỏng 9.623.551.961 cặp. Các cặp dùng chung truy vấn nên không phải quan sát độc lập.

**Bác bỏ giải thích ban đầu.** Trên các cặp CLIP và FP cùng sai, dương ở sau hạng 1.000 của CLIP, Local sửa ít hơn Perm 0,234 điểm khối lượng lỗi [−0,401, −0,057] và ít hơn Global 0,447 [−0,791, −0,166]. Ước lượng lấy mẫu phân tầng tối đa 16 âm đứng trước mỗi dương, theo trọng số AP gốc. Chỉ số này đo phần lỗi cũ được sửa. mAP tính chính xác trên toàn gallery. Chênh lệch Local và Visual có CI chứa 0. Chưa thể gán lợi ích cho chữ. Mốc Z + FP giữ CLS trước đây dùng tích vô hướng xác suất, khác hình học với cosine căn xác suất.

**Kiểm tra.** Hai GPU T4 trả mã 0 trong 2.730 và 2.696 giây cho cả 14 phép đọc. Bộ nhớ đỉnh khi lập chỉ mục 12.403.092.992 byte mỗi GPU. Đã đối chiếu 142 phần. Bootstrap 10.000 lượt ghép lớp, seed 42. Lần kiểm tra đầu tiên lệch tối đa 1,19e−7 khi đổi thứ tự gallery, dừng trước chấm. Bản b cố định tổng theo hàng và đệm phần tử có xác suất 0. Sau sửa, điểm khớp tuyệt đối trong kiểm tra. Có 6 sai khác chỉ số KD gốc tối đa 2,22e−16, không đổi vị trí top 100, 200 hoặc 512. Không kiểm tra chuyển giao.
