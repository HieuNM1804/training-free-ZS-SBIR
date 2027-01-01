# AP@200 có thể gần như không đổi khi mất 34 ảnh đúng

[Giao thức 2d43d971](ADDRESS_METRIC_PROTOCOL.md) · [Mã 5a4a2750](patchstudy/address_metric.py) · [Ext-1](patchstudy/address_metric_1.json) · [Ext-2](patchstudy/address_metric_2.json) · [Hàm chấm](ab_src/tf_sbir/metrics.py)

**Đối chiếu được mọi truy vấn.** Với mỗi quy tắc dùng bảng, chạy KD-SBIR trên 607 / 563 cặp ID và nhãn khác nhau xuất hiện trong 14.179 / 12.694 lượt. Các sketch cùng cặp có thứ tự và nhãn liên quan giống hệt nhau. Mở lại từng lượt và so với phép đếm thứ hạng float64. Sai số AP và precision lớn nhất dưới 0,000018 điểm cho năm quy tắc và hai split. Sử dụng thứ tự phá hòa 42, gán điểm thứ tự phân biệt cho cùng thứ hạng để tránh làm tròn phá hòa lần nữa.

Ext-2, chỉ số chính vẫn là mAP@200. A là tổng precision ở các vị trí đúng trong 200 kết quả đầu. h là số ảnh đúng trong 200 kết quả, R là tổng số ảnh đúng. Hàm chuẩn dùng A/max(1,h). Cột phụ dùng A/min(200,R). Cột cuối là phần trăm sketch có h=0.

| Phương pháp | mAP@200 | P@200 | Ảnh đúng trung bình | Mẫu số cố định | mAP@all | Trắng top 200 (%) |
|---|---:|---:|---:|---:|---:|---:|
| FP | 64,69 | 61,53 | 123,06 | 52,05 | 56,29 | 2,60 |
| P376 | 75,32 | 73,29 | 146,57 | 67,97 | 68,15 | 5,29 |
| Một bảng, chọn đường chéo | 74,49 | 73,96 | 147,92 | 71,27 | 73,75 | 16,11 |
| Xáo ngoài đường chéo | 74,32 | 57,13 | 114,26 | 55,01 | 34,69 | 14,31 |
| Trùng ID | 72,82 | 57,09 | 114,17 | 54,68 | 33,85 | 9,22 |
| Tích hai hàng | 74,33 | 73,84 | 147,69 | 71,04 | 74,38 | 16,29 |
| Đếm top 16 | 74,71 | 74,26 | 148,53 | 71,56 | 72,55 | 15,98 |

Cùng ID sketch, khôi phục phần ngoài đường chéo thay cho xáo 42 cho +0,17 [−1,01, 1,12] mAP@200, +16,83 [8,41, 26,59] P@200, +16,25 [8,23, 25,74] với mẫu số cố định và +39,05 [31,63, 46,20] mAP@all. Trong 5.027 lượt thu được thêm ảnh đúng, 2.272 lượt giảm AP@200. Từng ảnh đúng mới ở thứ hạng thấp có thể kéo trung bình precision của chính các vị trí đúng xuống. Kết quả không phải lỗi tính. Ở Ext-1, điểm chính mAP@all tăng 40,17 [31,93, 48,23] khi khôi phục bảng.

**Đánh đổi quan trọng cho người dùng.** Một địa chỉ duy nhất có thể khóa cứng cả 200 kết quả vào một nghĩa sai. Ở Ext-2, 16,11% sketch không có ảnh đúng trong 200 ảnh đầu, so với FP 2,60% và P376 5,29%. Ở Ext-1 là 15,94%, 3,51% và 7,03%. Chưa tách tác động của việc chọn địa chỉ khỏi việc gộp photo. Đây là vấn đề riêng cần giải quyết dù mAP chính vượt FP.

Nhánh research/sketch-address-metric, [chuẩn bị như trước](TABLE_INTERVENTION_RESULTS.md), chạy address_metric.py trên A100, 10 worker KD-SBIR qua training-free.ipynb. Khác với báo cáo lần trước lấy trung bình 3 seed tráo nhân 5 seed phá hòa, đây là kiểm tra trước trên một seed. Các khoảng là bootstrap lớp ghép 10.000 lần, chưa hiệu chỉnh nhiều phép thử. Mảng metrics chứa mAP@all, P@100, mAP@200, P@200, mẫu số cố định, trung bình h và R, phần trăm h=0. Chưa đo TU-Berlin.
