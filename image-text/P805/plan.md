# P805–807 · Mô tả có giữ tên ở đầu

Chẩn đoán 601 tên, tám từ đã giảm ở P717 và được đo tại P756. Không đưa vào goal zero-shot. Cùng điều kiện dot P758, β 90, không huấn luyện, đủ gallery, một sketch mỗi lần. Hai cách viết lại một cụm gợi đúng vật thể. Phẩy hoặc dấu chấm ngay sau tên, giữ số token và mọi từ còn lại. Giả thuyết là giữ trọn câu gốc trước cụm mô tả hạn chế việc mất tên đúng ở sketch. Đối chứng cụm chung giữ số token. Hai dấu câu so trên tất cả tám tên trước chọn, kể cả thất bại. Thử riêng mỗi phía và cả hai, giữ 600 tên còn lại mặc định.

P805 dùng mẫu P717 gồm 40 sketch mỗi lớp. Chọn riêng từng tên theo AP lớp ở mẫu chọn, kể cả quyền giữ mặc định. P806 đóng băng tám lựa chọn, đo từng tên và cùng lúc trên mẫu P720 tách nguồn, kèm câu chung thay cùng phía. So với ngắn, dài cũ và các lớp còn lại. Nếu có cấu hình tốt, đo thêm toàn bộ phần ngoài nguồn chọn, báo rõ việc dùng lại gallery. Khoảng 95% bootstrap theo nguồn trong lớp hoặc cụm lớp với mAP, 10000 lần seed 42. Chọn bằng nhãn phát triển, kết quả thăm dò.
2026-12-29T05:49:15.1057386+07:00
## P807 sau P806
Giữ nguyên tám lựa chọn. Đo tất cả sketch có nguồn trong P720, gồm cả P806 và phần còn lại báo riêng. Dùng nguồn chỉ để chia nhóm và bootstrap ngoài hàm chấm. Mẫu còn lại dùng chung nguồn với P806. Đo riêng harp để kiểm tra kết quả so với cụm chung cùng độ dài, dấu phẩy và cụm dài cũ phía photo, thêm hai trường hợp sketch có top 1 tăng nhưng AP khác chiều là dolphin và skyscraper. Dùng cùng bảng trên cả hai split kể cả khi tên không có lớp liên quan. Không chọn thêm. Báo khoảng trên các cụm nguồn cố định gallery.
2026-12-29T05:57:14.0388482+07:00
