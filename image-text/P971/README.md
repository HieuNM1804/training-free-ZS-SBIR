# P971 · Góc thay đổi có cho biết sketch nào được lợi?

**Loại hướng chọn can thiệp MLP.** Trên mẫu P376, AUC trong lớp khi dùng góc thay đổi để nhận biết sketch được lợi chỉ đạt 44,16% [39,48, 48,96] / 47,37% [37,67, 57,52]. Có 25/25 và 18/21 lớp đủ cả hai dấu. Trần khi biết trước truy vấn nào nên bỏ tương tác c>0 và m≤0 chỉ là +0,775 / +1,330 điểm. Không đạt +1,5. Ngay cả khi chọn tốt nhất giữa cả bốn nhóm và giữ nguyên P376 cho từng sketch bằng nhãn, mAP trên mẫu chỉ đạt 78,347 / 80,415. Đây là chẩn đoán dùng nhãn trên 1.000 / 840 sketch, không phải mốc phương pháp. Không kết luận về mọi cách sửa MLP.

Giữ các số đã chấm P967–968. Tính AUC từng lớp với hòa 0,5 và bỏ lớp thiếu một dấu chỉ trong AUC. Bootstrap theo lớp ghép 10.000 lần seed 42, kiểm tra bỏ lần lượt từng lớp. Tái lập bằng python report971.py. [Thiết kế](plan.md) · [Bảng](effects971.csv) · [Từng lớp](classes971.csv) · [Can thiệp](../P964/README.md).
