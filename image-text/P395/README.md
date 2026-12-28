# P395 · Tách tương tác tại LayerNorm đầu ViT

Loại. Trên 1.000 / 840 sketch với cùng gallery DD, thay thành phần tương tác giữa nội dung và vị trí cho 73,958 / 69,195 mAP. Chênh lệch so với DD cùng mẫu −2,465 [−4,305, −0,897] / −5,313 [−8,313, −2,712]. Top 32 thêm 26 / 22 tên, mất 62 / 60, cứu 4 / 2 từ sau hạng 512. Không tinh chỉnh.

Tách Shapley trên bốn trạng thái cho phần vị trí −2,478 [−4,324, −0,904] / −5,321 [−8,328, −2,710], phần nội dung +0,013 [−0,001, +0,028] / +0,008 [−0,021, +0,033]. Nửa có tương tác lớn so với nửa nhỏ trong từng lớp chênh +0,315 [−1,664, +2,480] / −0,306 [−4,417, +3,713]. Phân rã này chưa kiểm soát mức dịch chuyển của từng thành phần. Không suy ra rằng vị trí quan trọng hơn nội dung nói chung.

Chạy start395.py ln395a, measure.py và interaction.py cùng môi trường P382. Seed 42 và bootstrap ghép cặp theo lớp 10.000 lượt. AP DD cache trùng P350, DD chạy lại lệch tối đa 0,0042 / 0,0122 điểm AP. Từng nhánh dùng một ảnh và giữ nguyên mọi photo. Xem scores.csv và interaction.csv.
