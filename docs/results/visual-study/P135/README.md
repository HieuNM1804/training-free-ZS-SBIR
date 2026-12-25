# P135 · Tổng biên đã dương trước khi sửa

P134 dùng dấu tổng biên để kiểm tra khả năng tách hai lớp. Ngay ở NP dấu đó đã dương với 97,700% [97,294, 98,098] tổng trọng số lỗi CLIP và 97,088% [96,151, 97,825] phần Qfix sửa. Còn ít cơ hội đổi dấu. Dùng lại đúng 9.471.263 lần lấy mẫu mỗi nhóm. Kiểm tra khớp P134 ở cấp từng lớp và cả hai nhóm. 10.000 bootstrap theo lớp i, seed 42.

Gọi x và y là hai biên theo hai hướng đúng, U=x+y và V=x−y. Đặt H bằng 1 cho dương, nửa cho hòa và 0 cho âm. Đổi U trước rồi V, sau đó làm ngược lại. Trung bình hai mức thay đổi H(U+V) do U là cU. Phần còn lại là cV. Đây là phân bổ theo hai thứ tự thay, không phải can thiệp vào encoder. Khóa KD là (1+cos)/2 sau chặn nên các độ lớn liên tục dưới đây theo đơn vị khóa KD. Thay đổi dấu là đại lượng khác với ΔmAP.

|NP sang|ΔU × 100 có trọng số|cU|cV|
|---|---:|---:|---:|
|Qfix|1,098|1,136|0,504|
|Qfix, j sai lớp|0,567|0,307|1,333|
|Pfix|1,611|1,879|−0,077|
|FP|3,446|3,345|−0,518|

Nhóm đều Qfix có cU−cV = 0,632 [0,290, 1,024]. Đổi j sang sai lớp làm cU giảm 0,829 [0,661, 1,004]. Vẫn giữ x. Không coi cU là tỷ lệ gain do gỡ nhiễu. P136 dùng xung đột hai chiều cùng cặp photo, không chọn một j. Mã check.py kiểm tra độ khớp với P134 và tái lập từ agg.npz.
