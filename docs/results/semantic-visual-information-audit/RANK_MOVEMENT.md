# Sửa một cặp ảnh kề hạng có thể nâng mAP đến đâu?

Trên toàn bộ hai split Sketchy, với đúng gallery chính thức và evaluator KD-SBIR gốc, dùng nhãn để luôn sửa đúng **chính cặp** được chọn trong các phép chẩn đoán trước. Cặp được xác định sau khi loại ảnh nguồn của sketch, nhưng phép đổi vị trí và phép chấm dùng toàn bộ gallery. Ext-1 có 3.066 cặp phải đổi trong 5.291 cặp đã đo. Ext-2 có 3.467 trong 7.800. Lần lượt 3 và 5 lần đổi bắc qua ít nhất một ảnh trong gallery gốc.

| Phép đo có nhãn | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Semantic Dot | 75,3439 | 77,1021 | 72,6738 | 71,0954 |
| Sửa hoàn hảo đúng cặp đã đo, giữ nguyên thứ tự của những ảnh còn lại | 75,3497 | 77,1023 | 72,9160 | 71,0954 |
| Cho phép *mọi* ảnh dịch tối đa một vị trí, tối đa hóa AP và giữ precision của từng query ít nhất bằng baseline | 75,3711 | 77,1281 | 73,0398 | 71,1046 |

Một phép thử có thể cho biết tín hiệu chọn đúng lớp qua hai miền dù sửa duy nhất một cặp theo nó chỉ tăng **0,0058 / 0,2422** điểm mAP. Điều này đặt ra yêu cầu cho phép kiểm chứng tiếp theo: thông tin đó phải chấm thêm được nhiều ảnh cùng lớp nằm sâu trong gallery.

## Cận chính xác cho mọi phép sắp xếp với giới hạn dịch chuyển

Mỗi ảnh được phép đổi tối đa d vị trí so với Semantic Dot, và nhãn thật cho phép chọn thứ tự tốt nhất riêng cho từng sketch. Giới hạn áp dụng đồng thời cho cả ảnh đúng và ảnh sai ở mọi vị trí. Bảng ghi d nhỏ nhất để **mức tăng mAP trung bình** đạt mục tiêu.

| Điều kiện khi tối đa hóa AP | Ext-1 tăng 4 | Ext-1 tăng 5 | Ext-2 tăng 4 | Ext-2 tăng 5 |
|---|---:|---:|---:|---:|
| Giữ precision của mỗi query ít nhất bằng baseline | 234 | 321 | 17 | 22 |
| Cho phép đổi precision | 234 | 321 | 15 | 21 |

Ở Ext-1, với d=233, mAP tối ưu là 79,343611 so với baseline 75,343891, thiếu 0,000280 điểm để đạt đúng +4. Với d=234 đạt 79,355478. Vì vậy nên diễn giải là khoảng 230 hạng cho mục tiêu xấp xỉ 4 điểm, và khoảng 320 hạng cho 5 điểm. Điều kiện này là một cận cần cho phạm vi dịch chuyển của phương pháp. Nó không yêu cầu mọi ảnh hoặc mọi query đều đổi hàng trăm vị trí. Ext-2 có ngưỡng đánh giá riêng. Khi chỉ tối ưu AP@200, ở d=15 mAP tăng 4,0083 và P@200 giảm 0,2982 điểm. Vì thế báo cáo cả hai điều kiện.

Với R(t) là số ảnh đúng trong t vị trí đầu ban đầu, giới hạn trên của số ảnh đúng sau khi đổi thứ hạng là U(t)=min(R(min(n,t+d)), t−l+R(l)), với l=max(0,t−d). Top t chỉ có thể nhận ảnh đúng có hạng gốc không lớn hơn t+d, và mọi ảnh sai trong l vị trí đầu bắt buộc vẫn có mặt. Hai giới hạn đồng thời đạt được: giữ thứ tự tương đối giữa các ảnh cùng nhãn và ghép ảnh thứ j của từng nhãn theo thứ tự của nó. U(t) tăng từng bước 0 hoặc 1, và cả thời điểm xuất hiện mới của ảnh đúng lẫn ảnh sai thứ j đều cách hạng gốc nhiều nhất d theo các bất đẳng thức tiền tố. Với toàn gallery, đặt ảnh đúng sớm nhất tối đa hóa AP. Với cutoff K, duyệt từng số ảnh đúng m khả thi trong K, dùng min(U(t),m) ở t≤K rồi nối với một hậu tố khả thi. Có thể lấy hậu tố max(L(t),m) cho t>K, với L(t)=max(R(l), t−r+R(r)) và r=min(n,t+d). Điều này cần thiết vì evaluator chia AP@200 cho số ảnh đúng thực sự có trong top 200. Mọi ứng viên cho d nhỏ nhất cùng d−1 được phát lại trên toàn bộ query bằng hàm KD gốc. Mã cũng duyệt hết 2.560 trường hợp rút gọn để kiểm tra cả hai mục tiêu.

Các số là cận có sử dụng nhãn trên hai split Sketchy. [Mã](rank_movement_oracle.py) · [Ext-1](rank-movement-sketchy_1.json) · [Ext-2](rank-movement-sketchy_2.json) · [Hai metric của từng query](rank-movement-full-kd.zip)
