# Khớp tâm lớp và xếp hạng qua block 12 của CLIP

18/12/2026 · research/isolated-word-response tại 4922e206 · Kaggle T4 · Ext‑1 phát triển · RGB CLIP ViT‑B/32, 14.179 sketch và 17.100 photo. Giữ bản trùng. Đọc lại bằng layer norm và phép chiếu cuối đóng băng ở ba trạng thái CLS. Vector cuối của cả hai miền trùng từng phần tử với cache cũ. Các lớp chỉ dùng để đo. [Bảng](role_geometry.txt) · [Thiết kế](role_geometry-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_geometry.py) · [CPU](../../../experiments/ext1_pair_replay/role_geometry_report.py) · [Gram](role_geometry.npz).

Gọi Q và P là hai ma trận có mỗi hàng là một tâm lớp trừ trung bình đều của 25 lớp trong từng miền. Độ khớp là tích vô hướng Frobenius chia tích hai chuẩn. CKA tuyến tính so cấu trúc trong từng miền bằng cách áp dụng cùng công thức cho QQᵀ và PPᵀ. Tham khảo Kornblith và cộng sự, ICML 2019. Độ liên hệ với nguồn dùng tích vô hướng sau khi trừ trung bình trong lớp của các cặp sketch và ảnh gốc, chuẩn hóa bằng căn tích hai moment bậc hai. Mỗi lớp có trọng số bằng nhau, mỗi bản vẽ trong lớp có cùng trọng số. Đây là một tương quan, không phải accuracy tìm ảnh gốc.

| Biểu diễn | Độ khớp trước attention | Sau attention | Sau MLP | Liên hệ với nguồn sau attention → sau MLP |
|---|---:|---:|---:|---:|
| CLS |0,5103|0,6644|0,6373|0,0676 → 0,0629|
| Logit từ, trừ trung bình và cân theo prior |0,6444|0,7421|0,6711|0,0909 → 0,0853|
| z |0,2396|0,7393|0,6756|0,0858 → 0,0758|

CI95 ghép 25 lớp với 5.000 lượt, seed 42. Attention làm tăng độ khớp logit 0,0977 [0,0683, 0,1298]. MLP sau đó làm giảm 0,0710 [−0,0864, −0,0568] dù khoảng cách bình phương hai tâm miền giảm 2,6703 xuống 1,4435. Ở z hiệu ứng lên độ khớp −0,0637 [−0,1334, 0,0030] chưa rõ. Xem thêm [đối chứng trừ hằng](role_wordbias.md).

## Ảnh hưởng của MLP lên AP theo recall

Đánh giá đồng thời trước và sau MLP cuối ở cả hai miền. Với m ảnh đúng, gọi Fᵢ là số ảnh sai đứng trước ảnh đúng thứ i. Đóng góp vào AP là i/(i+Fᵢ)/m. Hạng được ghép theo i. Hai ảnh ở cùng thứ tự i có thể khác nhau. Chia theo (i−0,5)/m để tổng các cột tái lập Δ mAP trên toàn bộ truy vấn. Đây là các khoảng recall, không phải hạng 1–200.

| Đầu đọc | 0–25% | 25–50% | 50–75% | 75–100% | Δ mAP [CI95] | Δ tỷ lệ thắng cặp đúng–sai |
|---|---:|---:|---:|---:|---:|---:|
| Cosine CLS |−1,071|−1,635|−2,010|−1,519|−6,235 [−8,646, −3,994]|−3,908|
| z |+0,800|+0,984|+1,059|+1,459|+4,303 [1,666, 7,298]|+2,191|

Tác động dương của MLP với z trải khắp đường recall. Khoảng cuối đóng góp nhiều nhất. Thứ tự ảnh đúng và ảnh sai cải thiện dù độ khớp giữa tâm lớp không tăng. [Đối chứng cũ](role_link.md) cho thấy phép đọc từ tuyến tính đã thay đổi hiệu ứng so với cosine. Không thể gán toàn bộ thay đổi cho softmax. Các khoảng trên chưa chỉ ra patch hay từ nào gây ra khác biệt.

[Kế hoạch](role_frontier-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_frontier.py) · [CPU](../../../experiments/ext1_pair_replay/role_frontier_report.py) · [Dữ liệu](role_frontier.npz) · [Bảng](role_frontier.txt)

[Phân rã thứ tự từ và MVP ngoại suy bị loại](role_spectrum.md). Chạy role_spectrum, role_vocaborder và role_transportstep, sau đó các tệp _report tương ứng.

[Phân biệt tâm chung và chênh lệch tâm](role_common.md) · [Đối chứng thứ tự](role_orderbank.md) · Chạy `role_orderpartial_report` và `role_orderbalance_report` trên số liệu đã lưu.
