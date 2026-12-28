# P427 · Khi nào nên chọn một từ trong cặp?

Hậu kiểm có nhãn trên cùng cặp P426. Đo AP khi chọn từ có hạng DD cao hơn trong hai ứng viên do nửa gallery đối diện cung cấp. So với giữ đều cặp và rút ngẫu nhiên một từ. Đặt G là trị tuyệt đối của chênh AP từng cặp khi chấm chéo. Độ chính xác có trọng số G cần thiết để thắng cặp bằng (AP_cặp − mean(min(AP1,AP2)))/mean(G). Không chia cho G riêng lẻ. Bootstrap ghép lớp 10.000 lần seed 42. Chỉ xác nhận DD chọn tốt hơn giữ đều nếu CI cho chênh AP dương ở cả hai split. Không dùng cặp hay tỷ lệ này khi suy luận.
