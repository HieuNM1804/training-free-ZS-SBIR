# P168 · Phần lớn biến thiên giữa bản vẽ cùng nguồn nằm ở chênh lệch giữa lớp

Với FP, 81.9940 [76.5753, 86.1251]% biến thiên biên trong cùng nguồn được giữ lại khi thay từng photo bằng trung bình lớp. Cao hơn CLIP 5.1886 [2.6484, 8.4331] điểm phần trăm. So NP, tỷ lệ W/D giảm 0.0066 [-0.0026, 0.0146]. H1 và H3 đạt. H2 trượt. Phép tách này tính mọi cặp đúng và sai. Không kết luận FP làm bản vẽ ổn định hơn NP. Chưa biết biến thiên là tín hiệu hay nhiễu.

|Cách đọc|W|Q|I|Biên trung bình|D|Q/W (%)|W/D|
|---|---:|---:|---:|---:|---:|---:|---:|
|CLIP|0.00177|0.00136|0.00041|0.08508|0.01031|76.80543|0.17157|
|NP|0.01188|0.00930|0.00258|0.26491|0.07913|78.28878|0.15018|
|FP|0.01739|0.01426|0.00313|0.32811|0.12114|81.99403|0.14359|
|Psham|0.01873|0.01558|0.00315|0.35513|0.14257|83.19696|0.13138|

2.499 nguồn có ít nhất hai sketch trong 2.500 nguồn. Nguồn đơn vẫn được chấm truy hồi, chỉ thiếu ước lượng biến thiên nội nguồn. Tính Q bằng phương sai mẫu của biên trung bình theo lớp trong nguồn. I là phần thay đổi ứng với lựa chọn photo ở hai phía. Đối chiếu tổng Q và I với công thức từng cặp ở hai lớp đối lập cho nguồn đầu của mỗi lớp. D là bình phương biên trung bình theo từng cặp lớp, lấy trung bình sau bình phương. Giữ gallery, bootstrap 25 lớp. [Khóa](plan.md) · [Kết quả](decision.json). Chạy check.py với agg.npz.
