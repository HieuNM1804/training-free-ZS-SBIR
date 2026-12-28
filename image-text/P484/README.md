# P484 · Phân rã biên logit sau khi bỏ hướng tên

Mã hóa toàn bộ 14.179 / 12.694 sketch. Hậu kiểm cùng 836 / 959 neo và 84.557 / 81.809 xung đột P482. Phân rã phép chiếu cuối của DD với cùng mẫu số chuẩn hóa. Phần attention là tổng value với trọng số attention đã trừ 1/49. Áp dụng phép chiếu trực giao hướng tên thật vào từng thành phần. Kế thừa cách giải thích CLIP bằng phép chiếu tuyến tính của [Gandelsman và cộng sự](https://arxiv.org/abs/2310.05916).

|Phần của chênh lệch biên|Ext-1|Ext-2|
|---|---:|---:|
|CLS trước block cuối|14,59%|14,07%|
|Trung bình value kèm bias attention|22,74%|22,88%|
|Attention vượt trung bình|53,32%|55,23%|
|MLP cuối|9,42%|8,23%|
|Bias LayerNorm|−0,08%|−0,41%|

Phần attention ứng với 0,469 [0,427, 0,512] / 0,400 [0,350, 0,448] đơn vị logit. CI ghép lớp neo, seed 42, 10.000 lượt. Ở nhóm chênh AP từ 10 điểm, tỷ trọng tương ứng 57,18% / 48,94%. Đây là chênh lệch biên có điều kiện. Không diễn giải thành tỷ lệ lỗi hay mAP có thể thu hồi. Sai lệch lớn nhất khi tái tạo hiệu logit dưới 0,00002. Dùng P482, chạy start.py parts484a, run.py launch khi xong encoder, run.py check rồi report.py. [Bảng](parts.csv).
