# P863 · Chọn vùng và phần dịch logit chung

Dùng hai cặp của P862 cho chẩn đoán. Mỗi lần worker chỉ đọc một sketch. Gọi d là thay đổi logit của đúng một từ do thay câu ở phía sketch. Giả thuyết hướng B là phần dịch khiến cả hai lớp tăng điểm có thể ước lượng bằng cách đọc 49 vị trí với xác suất bằng nhau. Đối chứng CLS không nhận thông điệp mới và dịch vòng các value một vị trí bên trong head. P310 đã bác bỏ chỉ đọc attention trừ đều. Ở đây kiểm tra riêng thay đổi do prompt sau cả residual và MLP. Kế thừa cách phân tích thông điệp của Gandelsman et al. 2310.05916. Không dùng để chọn câu hoặc công nhận mAP.

So d−u với d và với d−b hậu kiểm P862. u tính cùng sketch, b lấy từ nửa nguồn khác sau chấm. Kiểm tra độ lệch tuyệt đối so b, khả năng xếp sketch đích trên lớp cạnh tranh bằng d−u và AP của phân bố khi chỉ đổi một logit. Bỏ nếu u không tốt hơn đối chứng không hiệu chỉnh về sai số tuyệt đối so b, hoặc d−u làm hại lớp cạnh tranh mà không tăng lớp đích với CI dương cả hai cặp. Khoảng tin cậy bootstrap theo nguồn 10.000 lần seed 42. Giữ nguyên ngưỡng sai số AP gốc tối đa 0,01 điểm, cả hai split chỉ phát triển.
2026-12-29T14:36:06.4071403+07:00
