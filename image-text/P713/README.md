# P713–714 · Ghép mềm có thể tự tạo đồng thuận giữa hai vùng

Trên 2.656 sketch và 1.328 photo tham chiếu của 83 lớp, lấy những cặp ảnh đúng và sai đứng cạnh nhau trong 50 hạng đầu DD. Chỉ xét cặp có ảnh đúng khác nguồn. Vẫn giữ toàn bộ gallery, kể cả ảnh nguồn. Có 19.661 cặp trên 2.345 sketch. Đối chứng ghép sai với đúng trong cùng truy vấn, chênh độ lớn biên log DD tối đa 0,01, giữ được 8.406 cặp. CI 95% ghép cụm lớp truy vấn 10.000 lần seed 42, trọng số theo số cặp. Không dùng làm rerank.

[P713](results713.csv) dùng 84 cạnh ngang dọc trên lưới 7×7. Sau block 10 và 11, tỷ lệ ảnh đúng vượt ảnh sai là 52,11% và 51,30%. Chênh với tráo vị trí cạnh −0,20 và −1,07 điểm phần trăm. Không đạt [điều kiện](plan.md).

[P714](p714.md) cho a_i = softmax(τYx_i) và z_i = Yᵀa_i. Trừ hai log phân bố rồi nhân với a_i − a_j làm hai hằng số chuẩn hóa triệt tiêu. Do đó τ(x_i − x_j)ᵀ(z_i − z_j) bằng KL(a_i‖a_j) + KL(a_j‖a_i) ≥ 0. Đây là hệ quả của softmax, không phải định lý về toàn bộ attention CLIP với key và value khác nhau. Phép thử số dùng hiệu logit để tính vế phải, sai số tối đa 1,91e−5. Sau tách ngẫu nhiên tọa độ thành hai nửa trực giao, một nửa chọn vùng và nửa kia chấm, tỷ lệ cạnh âm ở ảnh sai là 4,15% và 3,03%, so với 0% khi ghép và chấm cùng nửa. [Số liệu](absolute714.csv).

Tách hai nửa cho tỷ lệ xếp đúng 52,62% và 52,31%. So với tráo quan hệ lân cận, chênh +0,117 [−0,536, +0,782] và −0,132 [−0,851, +0,594] điểm phần trăm. Trên cặp đã ghép theo độ lớn biên DD, chênh +0,512 và +0,321, cả hai khoảng đều chứa 0. Ở độ sâu 11, tách hai nửa tốt hơn chấm cùng nửa 0,880 điểm nhưng vẫn sửa 4.774 cặp và làm sai 4.980 cặp. Không cộng các thay đổi của cặp kề thành mAP. Không có cơ sở phát triển bộ chấm theo phép này. [Bảng](results714.csv) · [Thiết kế P714](p714.md). Các ảnh sai là đối thủ DD trong top 50, không phải ảnh ngẫu nhiên. Việc chia tọa độ không bảo đảm độc lập thống kê.

Tái lập với report713.py, report714.py và các NPZ P690. Để tạo lại cache cần abd630, start.py, encode.py và worker đóng băng. Phần GPU chạy trên training-free.ipynb offline, không sử dụng TU. Bảng P713 khớp từng AP DD tham chiếu đã lưu.
