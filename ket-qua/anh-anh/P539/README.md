# P539 · Trần khi được chọn đường đọc bằng AP thực tế

Trên 1.000 / 840 sketch và toàn bộ photo DD, chọn đường đọc tốt nhất trong 32 dùng nhãn truy vấn và nhãn gallery để chấm. Cùng dữ liệu được dùng chọn và đánh giá. Kết quả chỉ dùng để đo dư địa. Không dùng khi truy hồi.

|Điều kiện|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Bộ chọn không nhãn P538|74,092|71,357|
|Chọn bằng AP|86,774|92,206|
|Chọn bằng AP, loại đề xuất trùng tên thật|85,821|92,113|

Với tên sau hạng 512, chỉ 18/132 và 25/160 có ít nhất một cách đưa tên đúng vào top 32. Loại tên khỏi đề xuất vẫn giữ từ đó trong đầu ra 32.875 từ. CI 95% theo lớp ghép 10.000 lần seed 42. Xem oracle.csv và checks.json. Truy vấn đã chọn khớp P538 về quyết định top 32, AP lệch dưới 0,006 điểm. Tái lập run.py launch, run.py check, report.py sau P525 và P538.