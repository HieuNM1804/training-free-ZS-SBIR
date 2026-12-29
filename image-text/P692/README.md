# P692–693 · Tín hiệu của bản vẽ thứ hai đến từ đâu?

Chỉ chẩn đoán D, 1.328 ảnh tham chiếu trên 83 lớp, mỗi ảnh có 2 sketch. Không có điểm phương pháp một truy vấn. Tính theo 2.656 lượt đảo vai, giữ nguyên gallery. Gọi q, s là DD của hai sketch. P là phép chiếu trực giao lên không gian sinh bởi 49 đóng góp FP của q sau khi trừ hướng tổng. Chuẩn hóa vector trước khi đọc qua 32.875 từ, beta 90. Bootstrap ghép theo lớp, 10.000 lần seed 42. Lấy AP từ P690 để phân nhóm sau chấm.

[P692](results692.csv) thay q bằng q + P(s−q). Trên 504 cặp chênh hơn 20 điểm AP, bản yếu từ 20,928 lên 44,412 khi biết trước s. Dùng không gian patch của bản cùng lớp khác nguồn đạt 44,994. Sau ghép độ dài bước, chênh riêng trừ mượn chỉ +0,081 [−2,468, +2,456]. Không qua [tiêu chí](plan.md).

[P693](results693.csv) tách trừ Pq khỏi cộng Ps bằng trung bình hai thứ tự. Trên nhóm trên, phần cộng Ps là +21,572 [19,091, 24,172] và phần trừ Pq là +1,912 [0,742, 3,094]. Nếu chỉ trừ Pq, trên toàn bộ tham chiếu là +0,170 [−0,424, 0,760]. Chưa có bằng chứng để xóa Pq. Chọn bản có AP cao trong cặp sử dụng nhãn và tạo thiên lệch, không suy ra một bản bất kỳ có thể sửa được q như vậy. Không dùng ghép nguồn khi suy luận. [Kế hoạch](p693.md).

Chạy report692.py và report693.py với NPZ, P690. GPU dùng cache abd614a và abd630. Phát lại AP DD và AP khi thay cả hai thành phần có sai lệch bằng 0. QR tái dựng được cả 49 hàng với sai số tối đa dưới 2,3e−16.

## P694 · Có thể thay hướng biết trước bằng từng hướng từ không?

Loại trừ hai trục toàn ảnh DD và FP, rồi dùng bình phương độ dài hình chiếu của hướng từ còn lại đã chuẩn hóa lên không gian 48 chiều từ patch. Với 59.840 cặp từ kề nhau trong top 32 chênh dưới 0,1 logit, nếu chỉ dùng từng từ để truy hồi trên tham chiếu, chọn bằng hình chiếu thay DD tăng 0,368 [0,043, 0,688] điểm AP trung bình của từ. So với không gian khác lớp tăng 0,623, so với tráo tọa độ tăng 0,593, so với khác nguồn cùng lớp +0,139 [−0,066, 0,356]. Đạt [điều kiện](p694.md) để kiểm tra một giả thuyết mới về bất định. Không đánh đồng AP của từ với mAP của sketch. [Bảng](results694.csv).
