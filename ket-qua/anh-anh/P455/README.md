# P455 · Đúng patch nhận tín hiệu từ CLS quan trọng đến đâu?

Tráo hệ số đọc CLS giữa các patch làm giảm 19,80 / 21,27 điểm mAP dù phân bố hệ số trong từng head được bảo toàn. Thay bằng trung bình ít hại hơn tráo ở cả hai split, chênh 9,53 [7,30, 11,94] / 9,86 [6,80, 12,85]. P455 xác nhận quan hệ giữa hệ số và bên nhận có vai trò lớn trong CLIP. Chưa chứng minh CLIP đang gán nhầm, chưa có cải thiện phương pháp.

|Phép thử riêng|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Tráo 49 vị trí|56,623|53,233|
|Đặt bằng trung bình|66,157|63,093|
|Tráo trong nhóm conv1 bằng nhau|75,843|73,286|
|Tráo giữa các vị trí có conv1 duy nhất|70,609|69,934|

Tráo trong nhóm lặp làm đổi trung bình 30,95 / 31,56 vị trí, tráo giữa các vị trí duy nhất đổi 16,04 / 15,40. Khác số lượng và biên độ, chưa xác lập so sánh nhân quả giữa hai nhóm. Không đồng nhất nhóm lặp với nền. Hoán vị khác ở mỗi head, cùng seed cho các tầng, nên chưa tách được sự nhất quán giữa các head. Bảo toàn phân bố có điều kiện tại đầu vào mỗi block, trạng thái tầng sau vẫn thay đổi.

Mẫu 40 sketch mỗi lớp, 1.000 / 840 sketch và 17.100 / 12.552 photo. Kiểm tra khôi phục P308, P350 và P351 bằng recovery.py. Mọi ID top 32 khớp, AP từng sketch của DD và trung bình khớp P454, sai số bảo toàn phân bố bằng 0. Chạy start455.py relay455a rồi measure.py và effects.py. Bootstrap lớp ghép cặp 10.000 lượt seed 42. [Kế hoạch](plan.md) · [Chênh lệch](effects.csv) · [Toàn bộ bảng điểm](scores.csv) · [Kiểm chứng](recovery.json).
