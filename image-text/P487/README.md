# P487 · Đối chứng số chiều cho P486

Với 768 kênh đã trừ trung bình, mỗi vector đầu vào nằm trong không gian 767 chiều. Trong phép phân rã P486 giữ cố định attention và mẫu số cosine. Vì thành phần được gán là hàm tuyến tính theo phép chiếu value, kỳ vọng của phép chiếu trực giao lên phần bù của 12 hướng ngẫu nhiên đẳng hướng cho hệ số 1 − 12/767 = 98,435%. Kết quả này dùng bất biến quay và vết của ma trận chiếu, không cần lấy mẫu xấp xỉ.

Phần ngoài 12 hướng thật chiếm 97,41% / 97,58%. Khi trừ kỳ vọng theo số chiều, chênh lệch logit là −0,00409 [−0,01225, 0,00455] / −0,00292 [−0,01061, 0,00248]. CI 95% bootstrap lớp neo, 10.000 lượt seed 42. Đây là bất định giữa các lớp, không phải phân bố trên các phép quay. Không nhận tỷ trọng 97% là bằng chứng có không gian con đặc biệt. [Bảng](expected.csv) tái lập bằng report.py với P486.
