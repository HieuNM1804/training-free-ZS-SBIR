# P416 · Dư địa của từ thay thế trong 32 từ đầu

Chẩn đoán dùng nhãn, không phải kết quả phương pháp. Giữ nhóm có tên trong từ điển nhưng cả bốn cách đọc P376 đều trượt 32. Xác nhận tên đúng vắng mặt trong danh sách 32 từ DD P301 của mọi sketch trong nhóm. Giữ DD ở phần còn lại.

|Phép chẩn đoán|Ext-1|Ext-2|
|---|---:|---:|
|Số sketch trong nhóm|3.253|3.910|
|DD trên toàn tập|76,251|74,527|
|Chọn từ cho AP cao nhất trong 32, có nhãn|81,560|84,336|
|Cho phép chọn cả DD, có nhãn|81,894|84,813|

Trên cùng nhóm, chọn từ theo AP nửa gallery A, chấm ở B rồi đổi vai. P302 giữ các bản trùng cùng phía. Điểm hai nửa không dùng so với benchmark. Tính trung bình hai chiều trước khi bootstrap 95% ghép lớp, 10.000 lượt seed 42.

|Trong nhóm khó, chấm chéo|Ext-1|Ext-2|
|---|---:|---:|
|DD cùng nửa|31,844|41,537|
|Chọn từ dùng nhãn ở nửa kia|54,926|68,809|
|Δ AP|+23,082 [19,150, 26,705]|+27,272 [20,400, 32,996]|
|Thắng DD theo cả hai chiều|87,80%|83,96%|

Có dư địa ngay cả khi không đưa tên thật vào 32. Phép chọn vẫn dùng lớp thật và nhãn photo, hai thông tin không sẵn có lúc suy luận. Một từ có thể có AP cao do thiên lệch lớp. Chưa có bằng chứng bộ chọn không nhãn có thể khai thác phần tăng này. Tái lập bằng report.py với P301, P302, P376. Xem reserve.csv.
