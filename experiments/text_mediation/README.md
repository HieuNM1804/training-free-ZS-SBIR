# P249 · Tách hai yếu tố ngôn ngữ của photo

Cố định sketch, ảnh RGB, đầu đọc Route và tích vô hướng qua một từ điển CLIP. Đổi hai phần của câu cho photo. Mỗi ô là một lần truy hồi độc lập. Ext-1 dùng mAP@all, Ext-2 dùng mAP@200. Cả hai đã dùng để phát triển.

| Mẫu câu phía photo | Ext-1 | Ext-2 |
|---|---:|---:|
| a photo of the … | 76,469 | 73,458 |
| a photo of a … | 75,780 | 73,955 |
| a drawing of the … | 76,151 | 72,828 |
| a drawing of a … | 76,251 | 74,527 |

Đổi photo thành drawing trong ngữ cảnh the làm thay đổi −0,318 và −0,629, trong ngữ cảnh a làm thay đổi +0,471 và +0,572. Hiệu của hai thay đổi là +0,789 [0,246 đến 1,405] và +1,201 [0,403 đến 2,137], dương ở 18/25 và 14/21 lớp. Đây là tương tác trên AP, chưa định vị nguyên nhân ở attention hoặc text encoder. CI ghép theo lớp với 10.000 mẫu, không điều chỉnh nhiều phép thử. Đổi cả câu cho kết quả trái dấu. Ở Ext-2 tổng tăng 1,069 nhưng chỉ còn −0,049 khi kiểm tra độ nhạy bỏ ba lớp đóng góp lớn nhất sau khi chấm. Không dùng số này làm điểm chính thức. Thay riêng đường truyền qua từ chỉ tăng 0,122 và 0,499. Bác bỏ hướng này theo ngưỡng đã đặt.

Xem scores.csv về sửa và phá cặp, channels.csv về tương tác, stability.csv về độ nhạy, runtime.csv về tính độc lập và số lượng, class_ap.csv về từng lớp. 14.179 × 17.100 và 12.694 × 12.552. Không đổi thứ hạng qua các phép thử thứ tự và tập con ở đầu vào kiểm tra. Số đo AP giữa các lần mã hóa khác nhau có sai số số học, dùng baseline chạy cùng lần.

Phân tích P236 beta 100 trong locality.csv và support.csv chỉ diễn ra sau chấm. Lân cận không phải đồng nghĩa. Khi hai từ chi phối khác nhau, cả hai đều ở top 10 sketch và ảnh đầu sai, từ của ảnh sai có nhiều hàng xóm top 10 hơn trong 40,0% và 42,5% trường hợp, ít hơn trong 23,9% và 26,3%. Vì vậy chưa có cơ sở để thưởng cho sự đồng thuận của từ lân cận.
