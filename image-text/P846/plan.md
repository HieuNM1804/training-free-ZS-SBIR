# P846 · Chứng cứ của từ bị lược ở sketch

Chẩn đoán hậu kiểm, tuyệt đối không truyền bản thứ hai, nhãn hay đường dẫn vào worker. Một sketch P767 mỗi lần. P506 đã bác đồng thuận vị trí cho AP một từ trong 32 từ đầu. Kiểm tra riêng một câu hỏi về quá trình vẽ. Với natural49 ở block cuối, trong từng cặp từ sát hạng 33–34, 35–36 tới 255–256, chỉ một từ có mặt ở top 32 của bản vẽ kia. So tác dụng của các head sau khi bỏ trục embedding chung bằng chiếu lên tiếp tuyến. Kế thừa phân rã tuyến tính của Gandelsman et al. https://arxiv.org/abs/2310.05916. Chưa có đề xuất novelty.

Từng head chiếu value patch qua Wout, centering, gamma và projection theo hướng từ vuông góc với embedding. Trừ trung bình value theo vị trí trước khi nhân attention. Đo tương tác chéo chuẩn hóa giữa head theo P506. So với dịch vòng riêng vị trí từng head, hạng hiện tại, tổng năng lượng và tổng đóng góp có dấu. Dùng cặp khác nguồn cùng lớp để xem hiệu ứng có đặc trưng cho nguồn. Báo tỷ lệ thắng trong từng sketch, trung bình qua sketch có cặp, khoảng 95% bootstrap lớp 10.000 lần seed 42. Bỏ nếu tỷ lệ không hơn 55% và CI so với dịch vị trí không dương ở cả hai split. Đo riêng liệu từ được xác nhận có AP một từ P302 cao hơn. Không đồng nhất với gain mAP.
2026-12-29T11:55:09.8038059+07:00
## P847 · Sau P846

P846 không qua ngưỡng đồng thuận vị trí. Một đối chứng có tín hiệu. Kiểm tra riêng tổng đóng góp có dấu (giữ attention trừ 1/49, chiếu theo tiếp tuyến của q natural49) trên tất cả 112 cặp, không dùng bản thứ hai để chọn. Đo tỷ lệ chọn đúng từ có AP riêng cao hơn có trọng số bằng chênh AP tuyệt đối P302. So hạng cũ và dịch vị trí theo từng head. Tách nhóm có tên thật sau hạng 32, loại mọi cặp có tên lớp. Đo thêm ghép chéo nửa gallery, dùng bên A xác định tỷ lệ thắng bên B theo trị tuyệt đối biên A, rồi đảo hai nửa. Nếu không hơn hạng cũ với CI dương trên hai split thì không dùng làm cơ chế khôi phục từ. Bootstrap theo lớp 10.000 seed 42.
2026-12-29T11:58:12.7358840+07:00
## P848 · Giữ từ cố định sau P847

Cùng từng cặp từ từ P847, tìm sketch lớp khác có cả hai trong hạng 33–256. So với quyết định theo trung bình phiếu có dấu của những sketch đó, sau khi chuẩn hóa mỗi sketch theo độ lệch chuẩn toàn đuôi. Kiểm tra thêm hai mức, yêu cầu cả hai từ đều nằm trong khoảng nửa đến gấp đôi hạng gốc hoặc mỗi từ lấy riêng trung bình từ các lớp khác trong cùng khoảng. Đo độ phủ, tỷ lệ thắng có trọng số như P847, CI ghép theo lớp đích giữ đối chứng cố định. Nếu phần hơn đối chứng không dương với CI trên cả hai split thì không gọi là tín hiệu riêng của sketch. Chỉ hậu kiểm.
2026-12-29T11:59:15.8372182+07:00
