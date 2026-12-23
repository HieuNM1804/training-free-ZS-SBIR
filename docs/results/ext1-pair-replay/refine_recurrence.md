# Photo gây nhầm lặp lại và sự đảo chiều sau chuẩn hóa

18/12/2026 · Sketchy Ext‑1 phát triển · research/lexical-refinement-invariance trên e04f01ef · Tesla T4. [Thiết kế](refine_recurrence-plan.md) · [GPU](../../../experiments/ext1_pair_replay/refine_recurrence.py) · [Dữ liệu](refine_recurrence.npz) · [CPU](../../../experiments/ext1_pair_replay/refine_recurrence_report.py) · [Kết quả](refine_recurrence.txt)

Bắt đầu từ [đóng góp +1,311 mAP của các photo sai](refine_side.md) khi thay độ dài vector, trong so sánh hai biểu diễn cùng hướng. Giữ nguyên điểm ảnh đúng ở mỗi lần thay phần của ảnh sai. Với m ảnh đúng, ảnh sai bị ảnh đúng thứ j vượt từ hạng fⱼ đến bⱼ đóng góp j/(m fⱼ bⱼ). Đổi dấu khi vượt ngược. Bốn trường hợp có hoặc không có hiệu ứng trung bình lớp và thay đổi ảnh đúng cho tổng khớp từng truy vấn với sai số dưới 5 × 10⁻¹⁵.

## Độ lặp qua lớp

Khi xét lớp sketch c và photo i thuộc lớp b khác c, dùng **23 lớp còn lại**. Với từng lớp ngoài, xác định phân vị của i trong lớp b theo tỷ lệ nó vượt ảnh đúng, rồi lấy trung vị qua 23 lớp. Chia hai nửa trong b, chia đều trường hợp hòa. Lấy toàn bộ 17.100 photo, gồm ảnh trùng. Chỉ tính nhóm sau khi có thứ tự.

| Cách chia photo trên 23 lớp ngoài | Nửa hay gây nhầm | Nửa ít gây nhầm | Hiệu và CI95 |
|---|---:|---:|---:|
| h, chuẩn L1 |+1,697|−0,386|+2,083 [1,749, 2,414]|
| F, fixed-prefix thuần ảnh |+0,855|+0,455|+0,400 [0,219, 0,577]|
| z, phương pháp đã thay độ dài |+0,029|+1,282|−1,253 [−1,545, −0,984]|

Với h, hiệu dương ở 25/25 lớp. Trong +2,193 điểm sửa được trước khi trừ phần mất, +1,956 đến từ nửa hay gây nhầm. Tổng ảnh sai mới chen lên làm mất 0,882 điểm. Với F, hiệu vẫn dương ở 20/25 lớp, nhưng nhỏ hơn nhiều. Hai nửa hay nhầm theo F và h trùng 60,54% khối lượng. Nếu xếp cao theo h nhưng thấp theo F, đóng góp vẫn +0,664. Trường hợp ngược lại đóng góp −0,178. Có yếu tố lặp riêng cho không gian từ.

H là tổng 601 tọa độ cũ của h. Trong mỗi lớp photo, xét tương quan Spearman giữa H và trung vị phân vị qua 24 lớp khác. Trung vị tương quan của 25 lớp photo là +0,700 với h, +0,103 với F và −0,429 với z. Số lớp có tương quan dương lần lượt là 24, 16 và 5. Sự đảo chiều gợi ý một số ảnh có thể đã bị hạ quá mức. Chưa chứng minh nghiệm có tương quan bằng 0 là tối ưu. Đặc biệt, nhóm xác định bằng z là nhóm sau can thiệp, chỉ dùng để mô tả.

Khoảng 95% ghép 25 lớp truy vấn 5.000 lượt seed 42, giữ gallery và nhóm cố định. Các cặp photo–lớp ngoài dùng chung dữ liệu nên chưa ước lượng bất định trên tập lớp hay gallery hoàn toàn mới. Tần suất đảo hạng đo trên mọi ảnh đúng của truy vấn. Đây là một đại lượng khác với số lần xuất hiện trong top k.

## Đối chiếu

[QB-Norm, CVPR 2022](https://arxiv.org/abs/2112.12777) dùng ngân hàng truy vấn, [DBNorm, EMNLP 2023](https://arxiv.org/abs/2310.11612) xét cả hai ngân hàng, [Dual Bank Sinkhorn](https://arxiv.org/abs/2508.02538) đặt bài toán cân bằng xác suất hai phía. [When Modality Gap Reduction Fails](https://arxiv.org/abs/2609.01103) chỉ ra sự tập trung dự đoán sau hiệu chỉnh trong phân loại CLIP. Các kết quả ở đây bổ sung phép đếm AP chính xác khi chỉ thay đổi vai trò âm và một đối chứng đổi không gian xếp hạng trên cùng tập photo. Không dùng ngân hàng ảnh, thủ tục chuẩn hóa lại hạng hay nhiều truy vấn để tạo descriptor. Tính lặp của lỗi tự nó không phải kết quả mới.
