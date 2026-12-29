# P630–642 · Khi căn chỉnh miền không sửa được hai truy vấn xếp sai ngược chiều

Cùng mẫu 40 sketch mỗi lớp, 1.000 / 840 truy vấn và đủ 17.100 / 12.552 photo. Giữ bản trùng. Cột đầu là mAP@all Ext‑1, cột sau là mAP@200 Ext‑2. Đây là mẫu phát triển. Các phép dịch và chiếu dùng 83 lớp tham chiếu tách rời, thuộc D. Một từ điển 32.875 token, β=90.

| Phép đo | Ext‑1 | Ext‑2 |
|---|---:|---:|
| DD | 76,423 | 74,508 |
| P376 | 76,238 | 74,810 |
| Dịch sketch | 75,601 | 74,376 |
| Dịch photo | 76,874 | 73,133 |
| Dịch hai miền về trung điểm | 76,889 | 75,207 |
| Chiếu lên mặt phẳng trung trực | 76,972 | 75,385 |

[P630](results630.csv) tái lập DD. [P631](results631.csv) cho thấy chuẩn hóa biên top 2 theo dao động giữa các sketch không dự đoán thứ tự của photo tốt hơn. [P632](results632.csv) dịch trung bình làm tỷ lệ đúng thứ tự hai từ của photo tăng từ 56,70% lên 60,17% trên tham chiếu. [P633](results633.csv) dịch sketch lại làm giảm mAP mẫu.

## Phép dịch có thể rút gọn

Gọi s và p là hai phân bố softmax ban đầu. Cộng a vào logit sketch và trừ a khỏi logit photo. Sau chuẩn hóa, điểm mới bằng

    D′(q,g) = (s·p) / [(s·exp(a)) (p·exp(−a))].

Với a cố định, chỉ thừa số photo tác động tới thứ tự. Tỷ số D₁₁D₂₂/(D₁₂D₂₁) bảo toàn. Hai sketch xếp sai ngược chiều trên cùng hai photo không thể cùng được sửa bằng phép biến đổi này. Lập luận yêu cầu tích vô hướng hai phân bố, cùng từ điển, không chuẩn hóa lại vector đặc trưng sau dịch.

[P634](results634.csv) sai số điểm tối đa 1,09×10⁻⁵. Bỏ thừa số truy vấn làm độ lệch AP tuyệt đối trung bình Ext‑2 là 0,01523 điểm, vượt ngưỡng 0,01. [P635](results635.csv) tái lập sai lệch do làm tròn khi đưa về [0,1] ở float32. Khi sắp trực tiếp hai dạng rút gọn ở float64, thứ tự trùng nhau. Giữ nguyên evaluator cho bảng chính.

## Kiểm tra theo độ sâu

[P636](results636.csv) lấy mẫu đảo theo thiệt hại AP, 512 lượt với hoàn lại, seed 42 và 2026. Độ phủ 99,78% và 81,27%. Với mỗi ảnh sai, xét 40 sketch cùng lớp của ảnh đó. Nếu sửa thứ tự bằng một hệ số theo photo, có trường hợp sẽ làm sai ít nhất một quan hệ đang đúng. [P638](results638.csv) chỉ xét thứ tự nghiêm ngặt sau làm tròn. Tỷ lệ có xung đột là 58,82% / 62,19% theo trọng số lỗi. Khi yêu cầu hai ảnh vào top 200 của truy vấn đối chứng, tỷ lệ còn 0,35% / 18,91%. Các tỷ lệ này không phải giới hạn mAP. [P637](results637.csv) FP sửa được cả hai chiều trong 12,52% / 12,25% các cặp sai ngược chiều khi xét mọi độ sâu.

## Kiểm tra trục miền

[P639](results639.csv) ước lượng hướng từ lớp tham chiếu chẵn để đo lớp lẻ và đổi vai. Khác biệt giữa lớp chiếm 33,05% / 58,15% phương sai theo hướng đó ở sketch / photo. [P640](results640.csv) chiếu cả hai lên mặt phẳng trung trực tăng +0,55 / +0,88 so với DD. [P641](results641.csv) chỉ sửa đồng thời 0,057% / 0,221% cặp sai hai chiều. [P642](results642.csv) chỉ trên tham chiếu, dùng nhãn để loại phần trong lớp sau dịch tăng +0,15. Cách này có thông tin đáp án, không áp dụng để truy hồi.

Loại P640 theo [tiêu chí](p640.md). Mức tăng so với dịch trung bình là +0,083 / +0,178. Chạy report630.py đến report642.py với NPZ tương ứng. Sau lỗi bộ nhớ, d640v.py chạy tuần tự cho cả P640 và P641, Ext‑2 trùng từng giá trị với lượt đầu. Không chấm TU hoặc công nhận kết quả toàn tập.
