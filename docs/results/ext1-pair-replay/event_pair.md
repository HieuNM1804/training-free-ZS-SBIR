# Kiểm tra trước khi thay biến ẩn từ một tên thành hai tên

18/12/2026 · Ext‑1 phát triển · research/distinct-latent-events trên e04f01ef · Tesla T4. [Kế hoạch](event_pair-plan.md) · [GPU](../../../experiments/ext1_pair_replay/event_pair.py) · [Dữ liệu](event_pair.npz) · [CPU](../../../experiments/ext1_pair_replay/event_pair_report.py) · [Bảng](event_pair.txt)

Với $r_w=z_q(w)z_g(w)/(z_q^\top z_g)$ và p là posterior photo trước khi chia căn prior, đặt $D=\log(1-\sum r_w^2)-\log(1-\sum p_w^2)$. Ở cùng một sketch và cùng điểm z, D càng lớn thì bằng chứng hai tên khác nhau càng lớn so với kỳ vọng theo riêng photo. Đo D trên mỗi ảnh đúng và nội suy từ hai ảnh sai có log điểm z ở hai phía gần nhất. Phân tích riêng khi ảnh đúng là chính nguồn và các đối thủ là 99 nguồn khác cùng lớp. Không thay đổi thứ tự retrieval.

| Đích | Tỷ lệ đủ hai phía | Chênh D và CI95 | Tỷ lệ D cao hơn nội suy và CI95 |
|---|---:|---:|---:|
| Lớp |59,56%|+0,199 [0,030, 0,438]|56,66% [50,85, 62,34]|
| Nguồn |97,69%|+0,049 [0,027, 0,080]|54,33% [53,17, 55,59]|

Lớp dùng 5.795.909 vị trí đúng có đối chứng trên 9.710.045, sau đó tính trung bình riêng từng truy vấn, nên tỷ lệ bao phủ trong bảng không bằng tỷ lệ gộp. Độ rộng log trung bình hai phía 0,177. Nguồn có 13.852 truy vấn từ 2.486 ảnh nguồn, độ rộng 0,071. Bootstrap ghép theo 25 lớp 5.000 lượt seed 42. Ảnh nguồn cân đều theo số bản vẽ đủ điều kiện.

**Đủ điều kiện thử MVP, chưa chứng minh hiệu quả mAP.** Khoảng 40% vị trí đúng thiếu đối chứng kẹp có thể chịu thiệt khi đổi thuật toán. Chi phí AP khác nhau giữa các vị trí. Sự tương quan với D không hàm ý thay đổi phân bố của cả 17.100 photo sẽ cải thiện mAP. Đối chứng cặp dùng dấu tích chưa làm tròn ở double so với cùng z của MVP. Việc tăng số tên không bảo đảm mỗi tên cung cấp một loại bằng chứng độc lập.
