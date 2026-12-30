# P947–949 · Điều gì quyết định tác dụng của một từ?

Mẫu phát triển cân bằng 40 sketch mỗi lớp, 1.000 / 840 truy vấn. Các thí nghiệm dưới đây dùng nhãn để hậu kiểm, không phải phép truy vấn hợp lệ để báo điểm. Tất cả 17.100 / 12.552 ảnh được giữ. Bootstrap ghép cụm lớp 10.000 lần, seed 42.

## P947 · Can thiệp từng cặp

Giữ tổng xác suất hai từ kề nhau trong top 32 DD. Dồn sang trái hoặc phải, giữ nguyên các từ khác. Đặt D = AP(trái) − AP(phải). Với dự đoán dấu s, tỷ lệ có trọng số bằng 50 + 50 Σ(sD)/Σ|D|. Trên cặp cách nhau tối đa 0,1 logit sau nhân 90, bỏ cặp chứa tên lớp khi phân tích, thứ tự DD chỉ đạt 49,31 / 50,45%. AP từng từ P302 đạt 81,05 / 88,93% nhưng dùng lại gallery. Ngay cả oracle chọn một cặp tốt nhất hoặc không đổi chỉ thêm 0,79 / 2,45 mAP. Giới hạn này chỉ áp dụng cho can thiệp trên và mẫu đã đo. Loại. P947b sửa sai khác thứ tự top 32 do kích thước phép nhân ở P947. [Thiết kế](plan.md) · [Bảng](effects947.csv).

## P948 · Kiểm tra trên nửa gallery khác

P948 và P948c chia theo hash vector ảnh, các vector giống hệt ở cùng nửa. Không dùng P948b vì cách chia lịch sử có vector trùng xuyên hai nửa. Dùng AP từ đơn ở nửa kia đạt 80,69 / 89,39%, dùng dấu D ở nửa kia đạt 98,26 / 95,75%. Hai phép đo đều cần nhãn. [Thiết kế](plan948.md) · [Bảng](effects948.csv).

## P949 · Cặp lặp lại tự nhiên

Cùng lớp khác nguồn chỉ phủ 6,53 / 14,74% tổng |D|. Khác lớp phủ 5,05 / 6,11%. Cả hai dưới ngưỡng 25%. Chưa thể suy rộng. [Thiết kế](plan949.md) · [Bảng](effects949.csv).

Chạy từng mã p947b, p948, p948c qua transfer.py abd630 MÃ launch rồi fetch.py MÃ trên cache Kaggle sau P934 và P871, tiếp đến report947.py, report948.py, report949.py. Chi phí chính là 33 thứ hạng mỗi sketch và mỗi phân hoạch. Không lưu thời gian GPU của các lượt này.
