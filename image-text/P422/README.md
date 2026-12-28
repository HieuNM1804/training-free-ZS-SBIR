# P422 · Đóng góp của ảnh đúng và ảnh sai phụ thuộc thang điểm

Hậu kiểm P416, so từ đứng đầu DD với một từ chọn **bằng nhãn** trong 32 từ DD trên nửa gallery kia. Chấm chéo hai chiều rồi lấy trung bình mỗi sketch. Cỡ mẫu 3.253 / 3.910. Dữ liệu được chia như P302. AP hai đầu khớp P302 với sai số tối đa 0,000018 / 0 điểm. CI 95% ghép theo lớp, 10.000 lượt seed 42.

|Chênh đóng góp ảnh đúng trừ ảnh sai, điểm AP|Ext-1|Ext-2|
|---|---:|---:|
|Thang DD|+33,43 [29,39, 37,47]|+33,89 [27,75, 39,90]|
|Chia trung bình|+13,47 [9,97, 16,77]|+12,01 [8,14, 15,04]|
|Chia RMS|+17,46 [11,89, 22,85]|+17,85 [10,81, 23,98]|

Tổng tăng so với từ đầu là 36,37 / 41,33 điểm trên nhóm này. Mốc so ở P416 là posterior DD đầy đủ nên số khác. Cả hai phép đối chứng chia theo thống kê của nửa chọn từ chỉ thực hiện sau suy luận.

## Giới hạn nhận dạng

Gọi A và B là điểm hai từ. Hai thành phần Shapley có hiệu bằng AP khi thay riêng B ở ảnh đúng trừ AP khi thay riêng B ở ảnh sai. Cộng hằng số đủ lớn vào B giữ nguyên xếp hạng A và B. Trong hai bảng lai, thay ảnh đúng đưa mọi dương lên trước, thay ảnh sai đưa mọi âm lên trước. Dùng hằng âm đủ lớn đảo ngược hai bảng. Do đó dấu hiệu ứng không xác định chỉ từ thứ hạng hai đầu. Chỉ có thể kết luận cho ba thang đã kiểm tra. Không đưa điểm lai vào thuật toán.

Tái lập bằng launch.py, fetch.py, report.py sau P301, P302, P308 và P376. Xem parts.csv.
