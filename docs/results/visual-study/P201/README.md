# P201 · Tác động của độ tập trung phụ thuộc vào cách đọc ảnh

**Chẩn đoán đạt các điều kiện đã khóa. Chưa có đóng góp phương pháp đủ mạnh.** Sketchy Ext‑1 phát triển, Kaggle offline, 14.179 sketch, 17.100 photo, 25 lớp. Một ảnh RGB mỗi đầu vào, giữ bản trùng, một từ điển CLIP 32.875 token, mỗi cặp một cosine. Seed 42. CI95 bootstrap ghép 10.000 lượt theo lớp. Chưa kiểm tra chuyển giao.

Cả Route và FP dùng cùng query cố định trên 49 patch. Route đưa thông điệp qua nhánh residual CLS và MLP cuối. FP đọc trực tiếp thông điệp sau phép chiếu đã bỏ bias và xử lý tâm. Root là căn xác suất, Unit là phân bố chuẩn hóa L2. Tên ghép ghi sketch trước photo, hậu tố FP chỉ cách đọc ảnh. Xem plan.md, sources.md và paths.py.

| Nhánh | mAP@all | mAP@200 |
|---|---:|---:|
| CLIP | 30,161 | 42,341 |
| FP | 69,159 | 77,421 |
| Qproj | 70,186 | 78,325 |
| P01 | 70,326 | 78,678 |
| Psham | 70,353 | 78,495 |
| Root | 61,129 | 72,919 |
| Unit | 71,925 | 75,957 |
| RootUnit | 60,810 | 69,179 |
| UnitRoot | 72,371 | 76,762 |
| RootFP | 75,318 | 77,222 |
| UnitFP | 75,252 | 76,891 |
| RootUnitFP | 75,783 | 78,800 |
| UnitRootFP | 73,031 | 75,095 |
| Route | 59,186 | 73,837 |

## Kết quả chính

Với Route, Unit hơn Root 10,796 [8,507, 13,201], tăng 25 lớp, sửa 10.861.291.222 cặp và làm hỏng 1.834.203.858 cặp. Dương vào top 200 là 722.611, ra là 571.847. Phần sửa lỗi chung sâu theo mẫu tăng 0,652 [0,391, 0,938] điểm khối lượng lỗi. Còn kém tích vô hướng lịch sử 4,796 điểm. So sánh hai lần chạy chỉ để tham khảo. Với FP, cùng thay đổi đạt −0,065 [−0,629, 0,521].

Phân tích bổ sung trong interaction.json. Khi giữ photo ở Root, chỉ đổi sketch sang Unit làm tăng 11,241 trên Route và giảm 2,287 trên FP. Hiệu hai tác động là 13,528 [10,915, 16,241], dương ở 25 lớp. Khi giữ photo ở Unit hiệu này vẫn là 11,645 [9,495, 13,900]. Hai cách đọc khác nhau nhiều phép tính nên chưa thể quy riêng cho residual hoặc MLP. Chênh lệch mAP giữa hai phía có thể đến từ độ khó của photo, khoảng cách giữa từ hoặc độ tự tin theo miền. Không kết luận đã tìm ra nguyên nhân của domain gap.

## Đánh giá cấu hình có điểm cao nhất

RootUnitFP đạt 75,783 mAP@all và 78,800 mAP@200. So RootFP cùng tài nguyên, tăng 0,465 [−0,564, 1,458] trên toàn gallery và 1,578 [1,092, 2,091] ở mAP@200. Chỉ là ablation thăm dò. Chưa đạt ngưỡng đóng góp +2 điểm. Ưu tiên dùng RootFP 75,318 làm đối chứng đối xứng. So Psham, 5,366 trong 5,430 điểm mAP tăng của RootUnitFP đến từ dương ở sau hạng 1.000 theo CLIP gốc. Đây là phân rã AP theo hạng ban đầu, không nói tất cả các ảnh đó đã vào top 200.

| RootUnitFP so với | Δ mAP | CI95 | Lớp tăng | Cặp sửa | Cặp hỏng | Dương vào top 200 | Dương ra top 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CLIP | +45,622 | [39,483, 51,840] | 25 | 29185240712 | 3171147098 | 1753183 | 708475 |
| FP | +6,624 | [3,577, 9,697] | 21 | 5428724304 | 2869947337 | 1189143 | 1108984 |
| Psham | +5,430 | [2,507, 8,455] | 18 | 4962184617 | 2918413815 | 1195935 | 1146788 |

## Tái lập

Hai T4, 2.819 và 2.772 giây gồm cả 14 phép đọc, đỉnh lập chỉ mục 10.057.845.248 byte mỗi GPU. Đã đối chiếu 142 phần và các mốc ảnh. Sau đảo gallery, điểm từng ảnh khớp trong các phép thử. Có 30 phép so sánh lệch thứ tự hoặc chỉ số, trong đó 16 khác vị trí top 200. AP và AP@200 giữ nguyên trong các ca này. Không xác nhận bất biến thứ hạng tuyệt đối. Đã sửa nhãn cột AP@200 và đối chiếu 14 dòng tổng hợp và 350 dòng theo lớp từ trường ap200 gốc.

Phép kiểm tiếp theo cần tách đường residual, bias và MLP cuối với attention, từ điển và biểu diễn xác suất cố định. Giữ nhánh ảnh mạnh làm đối chứng.
