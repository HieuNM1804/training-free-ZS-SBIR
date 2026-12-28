# P461 · Thêm đúng lớp gây nhầm vào phép ghép hai sketch

Chọn các cặp khác lớp có chung lớp photo vượt mọi kết quả đúng ở cả bốn cách đọc. Lớp đó phải có tên trong từ điển. Mỗi neo một phiếu, lấy trung bình đối thủ. Các số là tỷ lệ ghép đúng cả hai tên trên nhóm lỗi, có nhãn hậu kiểm.

|Ứng viên|Ext-1|Ext-2|
|---|---:|---:|
|Neo / số cặp có thứ tự|673 / 39.761|769 / 41.754|
|Hai tên đúng|89,18%|88,64%|
|Thêm tên lớp ngẫu nhiên|59,85%|58,63%|
|Thêm tên theo tần suất lỗi|50,37%|54,03%|
|Thêm lớp photo gây nhầm|15,65%|19,51%|
|Giảm so với ngẫu nhiên, điểm phần trăm|44,20 [41,30, 46,65]|39,12 [34,24, 47,46]|

Từng sketch cũng giảm 33,75 / 33,65 điểm phần trăm khi chọn một trong ba tên. Mức giảm ở hai sketch vẫn là 44,13 / 39,63 khi bỏ mẫu P350. Bootstrap cụm lớp neo 10.000 lượt, seed 42, cố định đối thủ. Kiểm tra độc lập mọi hoán vị bằng log và tích xác suất, không có hòa. Chạy test.py và verify.py sau P449, P460. [Kế hoạch](plan.md) · [Bảng](scores.csv) · [Kiểm tra](validation.csv).

Giới hạn quan trọng là nhóm đã chọn theo sai sót của DD. Kết quả cho thấy việc loại đối thủ thật làm bài kiểm tra dễ hơn, chưa kết luận tên gây ra lỗi truy hồi hoặc có thể cải thiện mAP. Cần kiểm tra không chọn sẵn ca sai.
