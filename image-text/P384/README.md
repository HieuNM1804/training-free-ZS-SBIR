# P384 · Kiểm soát hạng từ khi đo vị trí kề nhau

Loại hướng kề nhau. Trong 85 / 103 sketch mà cả bốn cách đọc P376 đều xếp tên thật sau hạng 512, hai patch có cosine cao nhất cho tên thật kề nhau ở 40,00% / 29,13% trường hợp. Từ liền hạng trong cùng sketch cho 26,47% / 32,04%. Hiệu số +13,53 [0,00, 23,63] / −2,91 [−14,93, 12,32] điểm phần trăm. Trừ đối chứng tráo vị trí còn +2,94 [−17,91, 18,40] / −2,91 [−14,84, 14,54]. Ghép theo khối 8 hạng cũng không cho kết quả ổn định ở nhóm này. Không dùng tín hiệu để sửa điểm.

Trên toàn bộ mẫu có tên, chênh so với từ liền hạng +8,70 / +3,89. Sau trừ đối chứng tráo, CI hai tập đều chứa 0. Cạnh kề là quan hệ trên lưới 7×7 sau trộn thông tin trong ViT. Không suy diễn đây là vị trí của hai nét vẽ. Độ lệch hạng tối đa 1 so với P376, không đổi nhóm ngoài 512. Chạy launch.py, fetch.py, report.py với cache P383. Seed 42, 10.000 bootstrap cụm lớp ghép cặp. Nhãn chỉ dùng hậu kiểm.
