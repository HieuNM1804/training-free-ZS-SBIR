# P380 · Tách cập nhật CLS khỏi patch

Phép chẩn đoán có nhãn, giữ xác suất tên và dãy xác suất của DD. Ở 85 / 103 sketch ngoài hạng 512 của cả bốn cách đọc P376, dùng cùng một chỉ số ngắt do P370 chọn trên nửa gallery khác, ngắt cập nhật 49 patch hơn ngắt riêng CLS +19,487 [11,798, 27,436] / +25,029 [19,656, 34,383] AP. Cho phép chọn vị trí ngắt riêng theo từng đường, lợi thế còn +17,029 [11,182, 23,400] / +19,472 [14,324, 29,994]. Trong hợp các lần ngắt, số ca khôi phục tên đúng vào top 32 là 21 / 11 với patch, 3 / 1 với CLS. Khi giữ cả 920 / 720 sketch có tên, chênh lệch với quyền chọn riêng là +5,409 / +5,230. Chưa kiểm soát độ lớn can thiệp và số token.

Chạy start380.py token380a, launch.py, fetch.py và report.py. AP dùng @all / @100 trên mỗi nửa, seed 42, giữ bản trùng. Sai lệch tuyệt đối trung bình khi so đầu mút với P370 là 0,000240 / 0,000345 điểm AP, tối đa 0,535 / 0,540. Không dùng quyền chọn bằng nhãn làm phương pháp.
