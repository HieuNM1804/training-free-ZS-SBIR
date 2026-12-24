# P120 · Hướng và độ lớn dịch chuyển ở block 11 có tác dụng riêng không?

Khóa 2026-12-25T03:35:58.3611030+07:00. Đây là chẩn đoán trên Ext‑1 đã khảo sát, không chọn phương pháp. Giữ KD, RGB, seed 42, CLIP ViT‑B/32, một sketch, một lượt encoder đóng băng, cosine, đủ 14.179 sketch và 17.100 photo. Không chỉnh hay chọn theo bất kỳ tập khác.

FP đạt 69,159, CLIP gốc 30,161. P119 cho thấy khi cân số cặp, P01 lợi 0,452 điểm so với tráo nhưng tổng −0,026. Trên cùng lỗi FP lấy lại ít hơn 0,8625 và mất ít hơn 0,8843. Cân theo truy vấn chưa giữ cùng vị trí ảnh đúng, cùng cơ hội đảo, cùng độ dịch từng photo. Có thể P01 chỉ dịch chuyển ít hơn. Giả thuyết đối lập là hướng dịch do đúng vị trí bảo vệ hạng đầu tốt hơn, độc lập độ lớn.

Gọi b là vector FP chuẩn hóa. R = P01 bỏ đường cộng a ở photo, giữ m(x+a). S là đối chứng tráo a trước MLP, I dùng hoán vị ngược. Với u bất kỳ, c_u=bᵀu, d_u=unit(u−c_u b), X_uv=c_v b+√(1−c_v²)d_u. Không đổi phía còn lại. Đối chứng đổi chéo hướng và góc chỉ để đo cơ chế. Không đề xuất X như thuật toán. So R−SR, RS−S, lặp R−IR và RI−I. Chạy thêm bản chỉ sketch, P00, B01, Qproj và CLIP. Kiểm tra góc trên từng ảnh. Tất cả đối chứng dùng một ảnh, không trộn điểm.

Với ảnh đúng hạng r ban đầu theo FP có b0 ảnh sai trước nó, L=min(b0,N_sai−b0). Ghép L ảnh sai gần nhất trước với L gần nhất sau theo thứ tự các ảnh sai trong FP. Đo riêng cặp sửa, hỏng và hiệu, nhân 1/(R_số_đúng r), ở các dải 1–200, 201–1.000, trên 1.000. Tính cả phần cơ hội bị bỏ, AP thật và hạng theo từng ảnh đúng trong dải cũ. Chiều sketch là đối chứng miền. Không lấy số ghép làm mAP hay suy ra khoảng cách cosine bằng nhau.

Giữ giải thích bảo vệ hạng đầu chỉ khi giảm hỏng ghép ở 1–200 và tăng hiệu ghép toàn bảng với CI95 dương trong cả bốn so sánh photo. Cần lợi thế photo hơn sketch khi lấy trung bình hai mức góc của S. Báo ΔAP thật, biên trên lỗi FP và CLIP, ảnh đúng vào/ra 200, lớp, ví dụ tăng/giảm lớn nhất từng lớp. Bootstrap ghép lớp 10.000 lần seed 42. Nếu trượt, dừng giải thích này. Không xét chuyển giao, không dò góc.
