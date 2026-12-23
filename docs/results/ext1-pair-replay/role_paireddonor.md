# Đổi miền của phần riêng trong thông điệp MLP cuối

18/12/2026 · `research/cls-recipient-contrast` · `4922e206` · Tesla T4 · Ext‑1. [Kế hoạch đầu](role_paireddonor-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_paireddonor.py) · [CPU](../../../experiments/ext1_pair_replay/role_paireddonor_report.py) · [Bảng đầu](role_paireddonor.txt) · [Kế hoạch lặp](role_donorprompt-plan.md) · [GPU lặp](../../../experiments/ext1_pair_replay/role_donorprompt.py) · [CPU lặp](../../../experiments/ext1_pair_replay/role_donorprompt_report.py) · [Kết quả](role_donorprompt.txt) · [Đối chứng xóa](role_writecycle.md).

Giữ truy vấn, ảnh cho, mô hình và 17.100 photo cố định. Thay S bằng S từ một sketch hoặc photo cùng ID cho. ID cho khác ID truy vấn. S là phần ghi MLP của CLS trừ trung bình patch. Đây là phép chẩn đoán có nhãn, không dùng khi tìm kiếm. Nguồn phương pháp là Gandelsman và cộng sự, ICLR 2024, arXiv 2310.05916 và Zhang cùng Nanda, ICLR 2024, arXiv 2309.16042. Dùng hai mã arXiv này thay cho liên kết tạm trong kế hoạch. Lần chạy lặp đầu dừng trước chấm do thiếu khai báo chỉ số truy vấn. Đã sửa và kiểm tra 2.500 ID khác nhau trong mỗi lần.

| mAP dùng S từ sketch trừ S từ photo | Cùng lớp | Khác lớp |
|---|---:|---:|
| Cosine |−11,45 [−13,96, −9,24]|−3,21|
| Đọc tuyến tính qua text L |+4,71 [2,00, 7,63]|+5,67|
| z |+4,62 [1,96, 7,89]|+2,03|
| z với prompt photo ở truy vấn |+3,06 [0,72, 5,55]|+0,89|

Lượt đầu seed 42 bác bỏ giả thuyết S tách ngữ nghĩa khỏi miền ở z. Bảng lấy trung bình ba lần lặp 43–45, một sketch mỗi ID nguồn, bootstrap 25 lớp 5.000 lượt. L trừ cosine đảo hiệu ứng cùng lớp 16,16 [13,31, 19,29], dương ở 25/25 lớp. So với L, z thay đổi tương tác 3,56 [2,03, 5,32]. Chưa có bằng chứng đổi dấu chỉ vì prompt. Không suy từ đây ra độ tốt của đặc trưng nguyên bản, hiệu quả cải thiện hoặc tính nhân quả với texture. Các lần lặp tái sử dụng cùng tập ID, ảnh cho nằm trong gallery, can thiệp có thể tạo trạng thái xa phân bố gốc.
