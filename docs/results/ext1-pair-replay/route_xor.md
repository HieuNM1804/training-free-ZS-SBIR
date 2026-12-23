# Quá nửa chi phí lỗi của z vẫn tồn tại khi hoán đổi hai đường cuối

18/12/2026 · research/spatial-vote-mediation trên e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Sketchy Ext‑1 phát triển. [Kế hoạch](route_xor-plan.md) · [GPU](../../../experiments/ext1_pair_replay/route_xor.py) · [Số liệu](route_xor.npz) · [CPU](../../../experiments/ext1_pair_replay/route_xor_report.py) · [Bảng chi tiết](route_xor.txt)

Trên **159.295.349.829** bộ sketch, photo đúng, photo sai, có 4.292.487.077 bộ mà photo sai đứng trên photo đúng ở cả bốn trạng thái của [thí nghiệm attention và MLP](route_mediated_ap.md). Chúng chiếm **12,559 [9,318, 16,491] trong 21,986 điểm mAP mất** của z gốc. Tỷ lệ 57,12% [52,95, 60,92] là phân tích bổ sung sau khi thấy bảng. Với cosine CLS tỷ lệ là 48,59% [43,16, 54,11]. Đây là phần chi phí hiện tại. Thay đổi các hạng khác cũng đổi chi phí của chính những cặp này. Không suy ra giới hạn cho mọi can thiệp attention.

## Khi nào thứ tự bắt buộc có tương tác?

Viết bốn bit theo NN, FN, NF, FF. Bit 1 khi photo sai đứng trước photo đúng. Nếu biên ảnh đúng trừ sai là a, a+d, a+m, a+d+m, hai tổng đường chéo bằng nhau. Mẫu 0110 và 1001 không thể xảy ra với biên khác 0 vì hai tổng trái dấu. Mọi mẫu khác có ví dụ nghiệm nguyên. Chứng chỉ mâu thuẫn này giữ nguyên dưới phép biến đổi tăng nghiêm ngặt riêng cho từng bảng. Thỏa điều kiện theo từng cặp chưa chứng minh tồn tại một ánh xạ cộng tính đồng thời trên mọi cặp.

Nếu có m ảnh đúng và ảnh đúng p ở hạng r, mỗi ảnh sai trước p góp 1/(m r) vào mất AP. Tính cho từng trạng thái, đổi dấu hai góc NN và FF rồi cộng để khôi phục tương tác AP. Chi phí là điểm trên toàn bộ tập.

| Mẫu | Ý nghĩa | Đóng góp vào tương tác và CI95 |
|---|---|---:|
|0110|Chỉ sai khi hoán đổi riêng một đường|+0,156 [0,108, 0,213]|
|1001|Chỉ sai ở hai trạng thái đồng bộ|−0,214 [−0,285, −0,149]|
|Hai mẫu trên|Không tương thích với biên cộng tính|−0,057 [−0,136, 0,017]|
|0010|Chỉ sai ở NF|+9,605 [7,527, 11,738]|
|Các mẫu nghiêm ngặt khác|Gồm cả 1111|−5,024 [−6,353, −3,808]|
|Điểm hòa trong ít nhất một bảng|3.025 bộ|+0,000001|
|Tất cả|Tương tác trên AP|+4,523 [3,178, 5,999]|

Nhóm 0010 là trạng thái đổi riêng phản ứng MLP nhưng giữ attention gốc. Đây là một đối chứng nhân tạo, không đại diện cho CLIP thường dùng. Các đảo hạng thuộc hai mẫu bất khả thi chỉ chiếm 0,475% chi phí lỗi ở NN. Cùng với [phép loại tương tác trên log điểm](route_factor.md), kết quả cho thấy nguy cơ diễn giải quá mức từ ablation. Không lấy tương tác làm lý do đề xuất bỏ hay cộng bù MLP. [Đối chứng tự nhiên](role_exchange.md) kiểm tra các cặp 1111 bằng bản vẽ khác cùng nguồn và chính ảnh nguồn.

Kiểm tra GPU bằng vét cạn trực tiếp các ví dụ có đồng hạng, kiểm từng ảnh đúng bằng cách cộng lại số ảnh sai đứng trước nó ở cả bốn bảng. Mọi lớp khớp kết quả sắp trực tiếp ở ngưỡng 10⁻⁸. Không xóa hay gộp photo. Bootstrap ghép theo 25 lớp, 5.000 lượt seed 42. CuPy 14.0.1 báo cảnh báo về API đồng bộ luồng ExternalStream. Lượt đã chấm hoàn tất.
