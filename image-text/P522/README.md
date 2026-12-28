# P522 · Giữ từ đứng đầu, loại trùng nguồn

Đo AUC so độ gần của một sketch với sketch cùng lớp khác nguồn và khác lớp. Cả ba cùng từ DD hạng 1. Có 160 và 158 neo đủ điều kiện. CI theo lớp neo 10.000 lần seed 42, cố định các sketch so sánh. Chỉ chẩn đoán, không dùng cho xếp hạng.

|Cosine trên|Ext-1|Ext-2|
|---|---:|---:|
|Vector DD|78,359|79,118|
|Logit trừ trung bình|79,328|79,409|
|Xác suất|71,886|66,545|
|Điểm trên các photo DD|79,303|69,126|

Mức giảm từ logit sang xác suất +7,442 [−0,696,18,838] và +12,865 [5,614,20,059]. Chưa qua điều kiện CI ở cả hai. Logit đã trừ trung bình có thể khôi phục bằng log xác suất trừ trung bình. Thay đổi hình học phụ thuộc vào đại lượng so sánh. Tái lập bằng run.py launch, run.py check và report.py sau P291, P308, P350, P351, P521. Xem effects.csv.