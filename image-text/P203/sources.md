# P203 · Các phép đối chiếu trên cùng một sketch

Ngày 26/12/2026. Nguồn trực tiếp là P201 (994a07e9) và P202 (b3ed75a0), nhánh `research/visual-readout-factorial`. Giữ nguyên 32.875 token, hệ số 100 và chuẩn hóa. P202 đã bác bỏ vai trò chi phối của residual. Hai câu hỏi là vị trí cộng bias và sự thay đổi thứ tự từ khi đưa bias vào.

Với h là thông điệp sau W, t là tổng W nhân bias V và bias đầu ra, g là trọng số LayerNorm, b là dịch cuối, P là phép chiếu, C là phép trừ trung bình kênh. Trước chuẩn hóa, đầu đọc có dạng ((C(h+t) nhân g) / độ lệch chuẩn đã cộng epsilon trong căn + b) P. A tắt b, L tắt t, AL giữ cả hai và FP tắt cả hai. Khi b bằng 0, hệ số chung dương triệt tiêu sau chuẩn hóa L2. MLP và residual ở phía sketch bị loại trong bốn ca. Không suy rộng sang mọi đường đọc.

Sắp thứ tự và gán lại giá trị là phép ghép phân vị thực nghiệm một chiều, chỉ để chẩn đoán. Dãy logits sau sắp xác định các xác suất sau sắp, gồm cả entropy nhưng cũng có thể thay đổi tương quan giữa nhiều giá trị. Stable sort phá hòa theo ID token. Không có tối ưu hóa, thay đổi độ dài từ điển, phép tính trên nhiều ảnh hay nhãn trong đầu đọc. Đối chiếu nền tảng và nguồn công trình phân đoạn, phân rã head và CLIP-SBIR ở sources.md của P202. Phép ghép không được coi là đóng góp mới.
