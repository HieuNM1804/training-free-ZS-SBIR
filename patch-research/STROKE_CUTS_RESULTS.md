# Các lưới đổi từ đứng đầu thường xuyên nhưng số lần cắt không dự đoán tốt AP

[Giao thức f7afc412](STROKE_CUTS_PROTOCOL.md) · [Mã 6673909b](patchstudy/stroke_cuts.py) · [Ext-1](patchstudy/stroke_cuts_1.json) · [Ext-2](patchstudy/stroke_cuts_2.json)

**Dừng cách chọn lưới ít cắt nét nhất.** Số tiếp giáp nét băng qua ô giảm trung bình từ 106,14 xuống 78,35 và từ 108,68 xuống 78,15 khi đổi lưới nhiều sang ít cắt. Tỷ lệ lưới ít cắt thắng AP trong các cặp khác số cắt chỉ 50,52 [50,01, 51,03] / 50,41 [49,98, 50,80] %. Tỷ lệ đổi từ mạnh nhất đạt 59,91% / 60,81% giữa các cặp. Đổi từ chưa đồng nghĩa với cải thiện nhận dạng.

| Cách đọc | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| P376 gốc 7 × 7 | 76,44 | 75,32 |
| Lưới 8 × 8 căn giữa | 66,29 | 66,96 |
| Ít cắt nhất | 66,86 | 67,51 |
| Nhiều cắt nhất | 66,32 | 66,76 |
| Kỳ vọng chọn đều bốn lưới | 66,53 | 67,19 |
| Trung bình xác suất bốn lưới | 70,38 | 71,52 |
| Trần có nhãn trên bốn lưới | 77,04 | 80,64 |

So với chọn đều, +0,34 [0,05, 0,61] / +0,31 [−0,04, 0,67]. So với nhiều cắt, +0,54 [0,05, 0,99] / +0,75 [0,16, 1,33]. So với P376, −9,58 [−12,69, −6,71] / −7,82 [−10,21, −5,46]. Trên nhóm FP mạnh P376 không có ảnh đúng, lưới ít cắt cứu được 102/217 và 82/161 lượt, lưới nhiều cắt cứu 100 và 89. Tác động của tăng số ô, nội suy mã vị trí và tịnh tiến nét chưa được tách. [PPOM](https://arxiv.org/abs/2608.13969) đã nghiên cứu tích hợp các pha dịch của patch. Không coi trung bình nhiều lưới là đóng góp.

Nhánh research/direct-stroke-cuts, chạy stroke_cuts.py sau [cache gốc](DIRECT_GAP_RESULTS.md) trên A100 qua training-free.ipynb. 10 worker, lô 96 ảnh × 5 lưới, 50,77 / 45,35 giây trong bước mã hóa. Kiểm tra khôi phục nguyên pixel ở lô đầu. So tái hiện đầu ra một ảnh riêng và trong lô sai số dưới 6 × 10⁻⁷. Tỷ lệ thắng tính trung bình các cặp hợp lệ trong sáu cặp rồi lấy trung bình đều theo sketch, bỏ 14 / 16 trường hợp mọi lưới bằng số cắt chỉ ở thống kê này. Khoảng theo lớp 95% seed 42 trên 10.000 lần, chưa hiệu chỉnh nhiều phép thử. Không dùng TU-Berlin.
