# Hạng theo lớp và hạng của đúng ảnh mẫu có đi cùng nhau không?

Trên Ext-1, [cấu hình đã khóa](../static-patch-read/README.md) tăng 8,504 điểm mAP so với B1 mạnh, đồng thời tìm đúng ảnh mẫu thêm 32 lần ở top 10. Tuy nhiên **ảnh mẫu thắng ít photo cùng lớp hơn**. Khi chỉ xét đối thủ cùng lớp, xác suất thắng trung bình giảm 2,135 [−4,125, −0,275] điểm phần trăm. Trên Ext-2 giảm 1,263 [−3,202, 0,740] điểm, với khoảng bao gồm 0.

![Thay đổi phân bố hạng nội lớp của ảnh mẫu](within-rank.png)

## Đọc biểu đồ

Với n photo cùng lớp, đặt u = (hạng nội lớp của ảnh mẫu − 1)/(n−1). Trường hợp bằng điểm tính nửa đối thủ, u = 0 khi ảnh mẫu đứng đầu duy nhất. Tại ngưỡng t, đồ thị so sánh tỷ lệ truy vấn có u ≤ t. Diện tích có dấu giữa đường chênh lệch và trục 0 đúng bằng mức thay đổi của xác suất thắng một đối thủ cùng lớp chọn đều. Đẳng thức được kiểm tra tại mọi điểm nhảy của phân bố. Mỗi sketch có trọng số bằng nhau.

| Thay đổi | Xác suất thắng nội lớp, điểm % Ext-1 / Ext-2 | Thay đổi số photo khác lớp đứng trước mẫu, trung bình | Thay đổi số lần trúng mẫu top 10 toàn gallery |
|---|---:|---:|---:|
| Nhân B1 với W của CLS gốc | −3,400 / −1,359 | −158,36 / −118,43 | −82 / −18 |
| Bản khóa so với B1 | −2,135 / −1,263 | −231,55 / −127,32 | +32 / +114 |
| Thay query sau AR trên CLS, cosine trực tiếp | +0,997 / +2,226 | −413,89 / −342,17 | +92 / +109 |
| Thay query sau AR trong bản kết hợp | −0,098 / +0,784 | −16,00 / −26,29 | +20 / +48 |

Ở hàng thứ hai, phần diện tích từ u = 0 tới 0,10 chỉ là −0,023 / +0,002 điểm phần trăm. Phần lớn suy giảm nằm ở các ngưỡng sau đó. Mức giảm đối thủ khác lớp tính bằng hiệu giữa hạng toàn gallery và hạng nội lớp. AR là chuẩn hóa attention chỉ trên patch. Hai hàng cuối thay cùng loại query ở hai hệ thống khác nhau.

Trên Ext-1, B1 tìm đúng mẫu 385 lần và bản khóa tìm đúng 417 lần, chỉ 122 lần trùng nhau. Trong 295 ca chuyển từ trượt thành trúng, 268 ca trước đó mẫu nằm ngoài top 10 nội lớp và 27 ca nằm trong top 10 nội lớp nhưng bị các lớp khác chen vào. Trong 263 ca đổi theo chiều ngược, số tương ứng là 250 và 13. Trên Ext-2, hai phương pháp trúng 380 và 494 lần với 146 ca chung. Có 348 lần cứu và 234 lần làm mất. Đây là các chuyển trạng thái quan sát được, không xác lập nguyên nhân độc lập cho mỗi thay đổi.

## Ảnh hưởng của bốn lớp chung

So sánh các hàng đã chấm của scissors, tree, wheelchair và windmill giữa hai split. Có 2.231 truy vấn mỗi bên. Trong mỗi lớp, chỉ số sketch và chỉ số ảnh nguồn lệch nhau một hằng số giữa hai split. Số photo cùng lớp bằng nhau. Ở 12 cấu hình toàn tập, điểm nguồn và trung bình điểm các đối thủ cùng lớp khớp trong 10⁻⁶, hạng nội lớp của mẫu trùng hoàn toàn. Trên 128 hàng pilot chung, các thống kê từ của sketch cũng trùng khớp. Không xem hai nhóm này là hai lần kiểm định độc lập.

| Nhóm truy vấn | Số sketch | B1 mạnh | Bản khóa | Chênh lệch mAP |
|---|---:|---:|---:|---:|
| Ext-1, 4 lớp chung | 2.231 | 62,470 | 74,487 | +12,017 |
| Ext-1, 21 lớp riêng | 11.948 | 69,579 | 77,426 | +7,848 [5,216, 10,451] |
| Ext-2, 4 lớp chung | 2.231 | 72,945 | 81,617 | +8,672 |
| Ext-2, 17 lớp riêng | 10.463 | 69,235 | 74,194 | +4,959 [1,053, 8,473] |

Mức 75,498 chính thức của Ext-2 không duy trì trên nhóm lớp riêng. Mức tăng so với B1 trên nhóm này còn gần 5 điểm. Bảng phân tầng truy vấn sau khi chấm, không rút gọn gallery hoặc tạo split mới. Hai giao thức thay cả đối thủ khác lớp và ngưỡng AP, nên bảng không tách riêng hai ảnh hưởng đó.

Trong [phép thay CLS ở cả hai đường từ trên pilot](README.md), W thay đổi +2,927 điểm trên bốn lớp chung của Ext-2 và −6,571 [−9,967, −3,566] điểm trên 17 lớp riêng. Khi chỉ thay sketch và giữ nguyên photo, ngay cả 492 sketch giữ nguyên từ đầu cũng giảm 2,379 [−4,893, −0,210] điểm mAP. Trong đó, 475 sketch giảm entropy. Cần tách thay đổi thứ tự các từ còn lại khỏi độ tập trung của phân bố để giải thích lỗi.

[CSV đầy đủ](overlap.csv) · [Đối chiếu các hàng](../../../experiments/redistribution_text_transfer/overlap.py) · [Đường hạng và chuyển trạng thái](../../../experiments/redistribution_text_transfer/source_ranks.py). Phân tích thăm dò sau chấm trên kết quả Kaggle đã băm. Dùng lại nguyên vẹn 17.100 / 12.552 dòng gallery, mAP@all / mAP@200. Hạng trung bình khi hòa, quy ước trúng mẫu khi hạng nhỏ hơn 11. Khoảng 95% lấy mẫu lại theo lớp, 5.000 lần, seed 42, chưa hiệu chỉnh nhiều phép thử.

```powershell
python -m experiments.redistribution_text_transfer.overlap
python -m experiments.redistribution_text_transfer.source_ranks
python -m experiments.redistribution_text_transfer.source_ranks --plot
```
