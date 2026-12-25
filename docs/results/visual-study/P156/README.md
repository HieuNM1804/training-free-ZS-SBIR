# P156 · Đổi value làm mất hạng kể cả khi cố định attention

**Giảm mAP ở cả bốn đối chứng, nhưng bác dự đoán giảm tỷ lệ sửa ngoài E.** Giữ nguyên trọng số đọc từng patch của mỗi head, thay value B10 bằng A11 ở cả hai phía. Bit đầu chỉ thứ tự, bit sau chỉ phân bố trọng số, 0 từ B10 và 1 từ A11. Các phép dò dùng chung đầu đọc FP, không phải đầu ra CLS gốc. [Kế hoạch](plan.md) · [Kết quả](decision.json) · [Dữ liệu gốc](../P151/README.md).

|Hiệu sau trừ trước|00|01|10|11|
|---|---|---|---|---|
|mAP|-2.965 [-4.893, -1.320]|-3.246 [-5.228, -1.545]|-3.183 [-5.137, -1.512]|-3.509 [-5.518, -1.788]|
|Đóng góp sau 1.000 theo hạng CLIP|-2.326 [-3.954, -0.969]|-2.525 [-4.180, -1.133]|-2.467 [-4.099, -1.102]|-2.684 [-4.340, -1.280]|
|Đóng góp ngoài ảnh nguồn|-2.960 [-4.886, -1.318]|-3.241 [-5.220, -1.542]|-3.179 [-5.130, -1.509]|-3.503 [-5.509, -1.786]|
|AUC nguồn trong lớp|-0.797 [-1.302, -0.286]|-0.910 [-1.421, -0.383]|-1.029 [-1.523, -0.520]|-1.158 [-1.660, -0.646]|
|Sửa lỗi CLIP ngoài E, điểm %|2.065 [1.543, 2.642]|1.972 [1.444, 2.553]|1.991 [1.469, 2.559]|2.214 [1.685, 2.795]|
|Số dương trong 200|-5.258 [-9.144, -2.013]|-5.618 [-9.671, -2.273]|-5.522 [-9.499, -2.195]|-5.942 [-10.059, -2.515]|
|Biên cosine ×100|-4.830 [-5.644, -3.935]|-4.915 [-5.733, -4.015]|-4.979 [-5.801, -4.066]|-5.043 [-5.870, -4.127]|

CI95 bootstrap ghép 25 lớp, 10.000 lượt, seed 42. Ext‑1 toàn bộ 14.179 sketch. E yêu cầu CLIP sai, B10 đúng, A11 sai nghiêm ngặt. Loại E khỏi mẫu tạo thiên lệch có lợi cho A11. Tỷ lệ sửa ngoài E tăng trên cả 25 lớp, không suy ra sửa tốt hơn nói chung. Dùng tối đa 16 âm phân tầng mỗi dương, trọng số tại hạng CLIP. Các chỉ số AP dùng đủ gallery.

Kiểm tra hậu nghiệm trên cặp đầy đủ ở ô 00 có 1.826.321.067 cặp sửa, 3.241.334.818 hỏng, 303.948 dương vào và 378.503 ra top 200. Trong cả bốn ô, số lỗi ròng tăng từ 1,415 đến 1,670 tỷ theo KD. Số cặp không quy đổi trực tiếp thành mAP. Có hòa theo P151. [Đếm](interaction.json). Chạy check.py ở thư mục chứa ket-qua. Tiếp theo kiểm tra phần còn giữ sau MLP trong [P157](../P157/README.md).

Kiểm tra hậu nghiệm với cùng mẫu số là toàn bộ khối lượng lỗi CLIP nghiêm ngặt. Trong ô 00, phần ngoài E đóng góp +1,961 điểm phần trăm và E đóng góp −3,633. Tổng −1,673 [−3,012, −0,452]. Trong bốn ô, tổng dao động từ −2,071 tới −1,673 điểm phần trăm. Vẫn tính theo trọng số hạng CLIP, chưa quy sang mAP. Kiểm tra E dùng B10 và A11 toàn phần. C110 là ô lai và không thể dùng thay cho đầu mút B10 trong phép kiểm tra này.
