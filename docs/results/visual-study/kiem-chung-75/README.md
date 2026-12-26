# Mốc 75 trên Sketchy Ext-1 có thể chứng minh điều gì?

Lỗi cần kiểm tra là liệu dịch β của LayerNorm cuối chỉ làm xác suất từ sắc hơn hoặc phẳng hơn. Kết quả bác bỏ cách giải thích thuần nhiệt độ cho đầu đọc đang xét. Chưa tách được miền ảnh khỏi vai trò truy vấn và tiền tố text. Cần hoán đổi độc lập các yếu tố này rồi lặp lại dự đoán trên dữ liệu chưa dùng để chọn giả thuyết.

## Lập luận

Với h là vector chiếu trước dịch, d = βW, tᵢ là embedding từ, điểm trước softmax là lᵢ = 100 tᵢ·(h+d)/‖h+d‖. Đặt p = softmax(l) và p₀ là kết quả khi d = 0. Khi đó

    log(pᵢ/pⱼ) = (‖h‖/‖h+d‖) log(p₀ᵢ/p₀ⱼ) + 100 d·(tᵢ−tⱼ)/‖h+d‖.

Nhiệt độ chỉ nhân mọi hiệu logit cùng hệ số. Muốn hấp thụ hoàn toàn d vào nhiệt độ, hai dãy logit sau trừ trung bình phải cùng hướng. Đẳng thức không quyết định dấu thay đổi của AP. P205 đã khóa cách kiểm tra trước khi chấm.

Giữ thứ tự token sketch theo cách đọc không β, giữ photo và từ điển cố định. Chỉ thay chuẩn logit đã trừ trung bình làm 75,318 xuống 75,118. Thay khoảng cách tương đối với chuẩn cũ làm còn 66,518. Thay cả hai đạt 71,362. Khôi phục cả thứ tự theo β đạt 70,367. Không cộng các hiệu ứng. Bật β riêng ở photo đạt 75,842 nhưng chênh lệch với 75,318 có CI95 [−0,342 đến 1,420].

## Giới hạn của mức tăng

Với 49 patch, tắt β hai phía, một cosine giữa hai vector căn xác suất trên 32.875 token đạt 75,318 so với cosine ảnh 69,159. Mức tăng 6,159 có CI95 [3,168 đến 9,123]. Trong đó 6,135 đến từ các ảnh đúng từng đứng sau vị trí 1.000 ở CLIP gốc. Cộng đóng góp AP theo cùng ID ảnh đúng ở hai lần đo, không cắt gallery. Nhóm này có nhiều dư địa cải thiện. mAP@200 thay đổi −0,199 [−2,639 đến 2,072]. Xác suất ảnh nguồn thắng một ảnh khác cùng lớp giảm 2,222 điểm phần trăm [−4,256 đến −0,293], tính hòa nửa điểm.

Có 5.773/14.179 truy vấn tăng AP nhưng giảm khả năng nhận ra ảnh nguồn. Hai thay đổi này cùng xuất hiện ở mức trung bình trên 15/25 lớp. Khi lần lượt bỏ một lớp khỏi thống kê sau chấm, chênh lệch mAP còn từ +5,457 đến +6,985.

Chạy `python paired.py` với các thư mục P205 và P207 ở cạnh thư mục này. Mã kiểm tra SHA-256 của 284 đoạn, ID sketch, gallery, số lớp, các hàng trùng và tổng AP. Kết quả trong [paired.json](paired.json) dùng bootstrap ghép theo 25 lớp, 10.000 lượt, seed 42. Phân rã bổ sung có tính thăm dò. Xem [kế hoạch](../P205/plan.md), [P205](../P205/README.md), [P207](../P207/README.md) và [P108](../P108/README.md).


## Đối chiếu với tài liệu

ClearCLIP (arXiv 2407.12442) phân tách residual và attention cho phân đoạn. CLIP for All Things Zero-Shot Sketch-Based Image Retrieval (Sain và cộng sự, CVPR 2023, mục 4) học prompt và tinh chỉnh LayerNorm. Hai công trình này làm yếu tuyên bố mới chỉ dựa trên thao tác với tầng cuối.

Trong phân tích này cần tách việc phân phối lại cùng một bias giữa các số hạng sao cho tổng bảo toàn khỏi thao tác đặt β bằng 0. Chỉ thao tác sau làm thay đổi vector tổng. Trong can thiệp chỉ ở sketch, với photo chuẩn hóa p⁺, p⁻ giữ cố định, đặt Δp = p⁺ − p⁻. Dấu biên đổi từ dương sang âm khi và chỉ khi 0 < h·Δp < −d·Δp, không tính hòa. Điều này dự đoán được cặp có nguy cơ đổi hạng trước khi nhìn mAP. P207 đếm cặp bằng quy tắc phá hòa của evaluator.

Bước tiếp theo đã khóa trong P206 dùng một phép đổi tọa độ trực giao chung cho các vector text. Phép đổi bảo toàn mọi tích vô hướng giữa các từ rồi phá hướng đối sánh với ảnh. Tách thứ tự và khoảng cách điểm của từng ảnh để kiểm tra phần nào thực sự cần sự ăn khớp ảnh và từ. Không dùng dữ liệu từng phần để kết luận trên 17 lớp còn lại. Đối chứng này không tách được tác động của tiền tố khỏi miền ảnh.


## Từ thay đổi logit đến đảo hạng photo

Với a là logit sketch, b là logit photo và Z(a) là tổng exp(aᵢ), tích vô hướng hai căn xác suất bằng S(a,b) = Z((a+b)/2) / √(Z(a)Z(b)). Giữ hai photo b và c cố định. Đặt M(a) = log(S(a,b)/S(a,c)), r_b = softmax((a+b)/2), tương tự cho r_c. Với mọi thay đổi v ở logit sketch, thế trực tiếp vào S cho

    M(a+v) = M(a) + log E_{r_b}[exp(v/2)] − log E_{r_c}[exp(v/2)].

Khi b đúng, c sai, M(a)>0 và v làm vế phải âm thì thứ tự bị đảo. Phần chuẩn hóa chỉ phụ thuộc sketch triệt tiêu. Kết quả cho thấy vì sao cùng thay đổi ở sketch có thể làm hỏng một cặp và sửa cặp khác. Đẳng thức áp dụng cho điểm trước khi làm tròn. Không quy tần suất lỗi thật cho một thành phần chỉ từ đẳng thức. [rank_identity.py](rank_identity.py) kiểm tra số học bằng 1.000 bộ vector nhân tạo. Không dùng dữ liệu benchmark cho kiểm tra này.


## Kiểm tra trên cùng truy vấn và cùng bộ ba

**Lỗi cần kiểm tra** là suy diễn từ AP trung bình sang tác động của β trên từng truy vấn. Cùng thay đổi khoảng cách tương đối giữa điểm từ giữ nguyên thứ tự và chuẩn logit, nhưng hai dạng đọc sketch có hiệu ứng trái dấu. R(a) = √softmax(a), U(a) = softmax(a) / ‖softmax(a)‖₂ = R(2a). Photo giữ R. Bác giải thích chỉ do mức co giãn β tự tạo ra. Chưa loại trừ vai trò nhiệt độ nói chung.

|Chuẩn logit|Δ mAP R|Δ mAP U|Hiệu U trừ R và CI95|Sketch R giảm U tăng|Chiều ngược|
|---|---:|---:|---:|---:|---:|
|Trước β|−8,800|+1,678|10,478 [7,766 đến 13,656]|5.822|190|
|Sau β|−3,755|+2,500|6,255 [4,752 đến 7,937]|5.206|345|

Có 4.106/14.179 sketch có cùng hai dấu ấy ở cả hai chuẩn. Các chênh lệch U trừ R dương ở 25/25 lớp tại mỗi chuẩn. Kết quả thăm dò. Chưa phải bằng chứng chuyển giao. [Mã ghép](within.py) và [kết quả](within.json).

Đặt A,B,C,D là trạng thái đúng của cùng bộ ba khi lần lượt dùng FP, Space, Scale, Shape. Mỗi trạng thái bằng 0 hoặc 1. Muốn đếm số lần khôi phục khoảng cách gốc sửa đúng ở cả hai chuẩn, cần đếm (A,B,C,D)=(1,0,1,0). Sáu bảng cặp không định danh hoàn toàn số này. Dùng 14 trạng thái khác hằng và các bất đẳng thức tuyến tính đúng trên từng trạng thái để chặn số giao mỗi sketch, rồi cộng. Với R, số bộ ba sửa chung nằm trong [1.801.021.224 đến 1.915.943.278], tương ứng 83,99–89,35% trong 2.144.219.912 bộ ba khi giữ chuẩn sau β. Đây là cận số học, tách khỏi khoảng tin cậy. Dùng [overlap.py](overlap.py) và [consistency.py](consistency.py) để đối chiếu với quy hoạch tuyến tính và kiểm tra chiều ngược. [Số liệu](consistency.json). Bước kế là hoán đổi tiền tố trong P210 và kiểm tra hướng của hiệu ứng ở từng ô.
