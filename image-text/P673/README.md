# P673 · Chọn chung một từ thay cho hai lần chọn độc lập

Kiểm tra đối chứng [Moulton và Jiang, công thức 2](https://arxiv.org/abs/1809.04052). DD cho xác suất trùng từ khi hai phía lấy mẫu độc lập. JP dùng chung một dãy biến ngẫu nhiên mũ. H là tổng min theo từng từ, giới hạn trên của xác suất trùng từ với hai phân bố biên cố định. Tính chính xác JP bằng sắp tỷ số, kiểm tra với công thức trực tiếp và đổi vai tại 32 chiều, JP ≤ H với sai số 1e-5 ở 32.875 chiều. Đây là prior art.

Dùng mẫu 1.000 / 840 sketch, đủ gallery. Chỉ hậu kiểm các cặp theo P647v, ảnh đúng so với nội suy giữa hai ảnh sai kẹp điểm log DD. Trong phần thiệt hại do các ảnh đúng được xếp hạng, ghép được 93,52% / 60,07% tại 1% và 98,13% / 88,48% tại 5%. Ext‑2 có 40 sketch không có ảnh đúng trong top 200, tách khỏi trọng số này. Độ lệch tối đa khi phát lại AP DD so với P662 là 1,79e−7, sai khác trọng số với P647v bằng 0.

Ở 1%, JP chênh −0,00415 [−0,01210, 0,00296] / +0,00095 [−0,02569, 0,02214]. Ở 5%, JP chênh −0,00434 / −0,00345. CI 95% của JP và JP/H chứa 0 ở cả 8 phép thử. [Loại theo kế hoạch](plan.md), không chấm mAP JP. Mỗi CI ghép cụm lớp truy vấn, 10.000 lượt seed 42. [Bảng](results673.csv). Chạy `python report673.py` với P662 và P643. GPU chỉ hậu kiểm trên cache P662, có dùng nhãn để chọn cặp nên không phải mã suy luận.
