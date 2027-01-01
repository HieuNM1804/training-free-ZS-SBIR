# Một số ít patch có nhận ra đối tượng mà phần còn lại bỏ sót?

## Kế hoạch trước khi đo

Ở [đối chứng đã khớp góc](PATCH_IDENTITY.md), khả năng chọn hàng tốt nhất tăng trong khi trung bình giảm. Một giải thích có thể bác bỏ là chỉ một nhóm nhỏ patch thật nghiêng mạnh về phía ảnh đúng. Một giải thích cạnh tranh là các patch cực đoan chỉ phản ứng với thuộc tính gây nhầm, hoặc nằm về cả hai phía. Thử nghiệm này kiểm tra **dấu** của phần bất đối xứng. Chưa suy ra từ trần cao rằng bất đối xứng sẽ giúp truy hồi.

Với một sketch, gọi A là 200 photo đầu của QG, B là 200 photo đầu của FP. Hai danh sách được tạo độc lập với nhãn. Đặt d bằng trung bình vector FP photo trong B trừ trung bình trong A. Các ảnh chung tự triệt tiêu. Với 49 hàng patch P, lấy a = Pf, H là phép chiếu trực giao ra ngoài hai cột 1 và a. Đo x = HPd. Phép chiếu loại mức ủng hộ trung bình và phần tuyến tính theo mức gần FP. Phép trộn trước giữ nguyên chuẩn x. Dấu của tổng lập phương các phần tử x có thể thay đổi. Nếu một tập nhỏ dưới một nửa có cùng mức ủng hộ dương còn các patch khác có cùng mức âm, trung bình bằng 0 buộc tổng lập phương dương. Thực tế phân bố có thể phức tạp hơn mô hình hai mức này.

Giả thuyết là dấu dương dự đoán B đúng hơn A. Dùng cùng dấu làm quyết định duy nhất trên mọi sketch, nếu bằng 0 giữ A. Không điều chỉnh ngưỡng sau khi xem điểm. Đối chứng gồm dấu của trung bình patch, FP, patch do 12/200/400 chọn và cùng phép đo lập phương trên 3 bộ hàng trộn khớp chuẩn. Tất cả quyết định chỉ nhìn sketch và photo không nhãn. Đo AP khi dùng B hoặc A theo quy tắc, số điểm lấy lại và mất đi, sau đó soạn thống kê theo nhãn. Chênh lệch chính là so với luôn dùng QG, chênh lệch cơ chế là so với trung bình ba hoán chuyển đối chứng. Lặp lại với hai nửa gallery bằng cùng seed 42 và quy tắc 100 ảnh. Chọn trên A₁,B₁, chấm quyết định dùng QG hay FP trên nửa 2. Đổi chiều, lấy trung bình trên một sketch. Đo AP toàn nửa ở Ext-1 và AP@100 ở Ext-2. Khoảng bootstrap 95% theo lớp ghép cặp, seed 42, 10.000 lần.

Chỉ xem xét như một cơ chế truy hồi nếu chênh lệch trên toàn gallery đạt ít nhất +1 điểm ở cả hai split, cận dưới của hai phép so sánh chính đều dương, hiệu ứng giữ dấu khi tách nửa và vượt các đối chứng đơn giản. Nếu không đạt thì dừng cơ chế, kể cả nếu một nhóm con có cải thiện. Mốc +1 sàng lọc này không thay thế yêu cầu về tính mới và mức tăng có ý nghĩa so với các đối chứng mạnh khác. Đây là kiểm tra thăm dò trên hai split đã xem. Không ghép các điểm có lợi từ nhiều cấu hình.

## Kết quả và quyết định

**Loại quy tắc chuyển cả bảng xếp hạng theo dấu.** Kế hoạch ở `c992052c`. QG là phương án giữ truy vấn CLS tự nhiên, chỉ đọc 49 key/value ở block cuối của sketch, dùng CLIP gốc cho photo, từ điển và chỉ mục gallery như [báo cáo chính](COUNTEREVIDENCE.md). Hàng tách nửa là trung bình hai chiều với cùng sketch. Toàn bộ cột điểm dưới đây tính theo điểm phần trăm. Hai cột lấy lại và mất là đóng góp trên tổng số truy vấn.

| Split | Gallery | QG | Quy tắc | Lấy lại | Mất | Chênh lệch [95%] |
|---|---|---:|---:|---:|---:|---:|
| Ext-1 | Đủ | 84.05 | 78.90 | 0.34 | 5.48 | -5.15 [-6.46, -3.91] |
| Ext-1 | Tách nửa | 83.98 | 78.79 | 0.34 | 5.52 | -5.18 [-6.50, -3.92] |
| Ext-2 | Đủ | 77.65 | 74.34 | 1.98 | 5.30 | -3.32 [-4.94, -1.67] |
| Ext-2 | Tách nửa | 77.64 | 74.49 | 2.05 | 5.19 | -3.14 [-4.73, -1.53] |

Kết quả với patch thật hơn quy tắc tương tự dùng patch trộn +1,66 và +2,26. Tần suất chuyển khác nhau. Kiểm tra hậu nghiệm `ce_rate` lấy kỳ vọng của chuyển ngẫu nhiên cùng tỷ lệ trong mỗi lớp làm chuẩn riêng cho từng quy tắc. Chênh lệch sau hiệu chỉnh còn +0,77 [0,31, 1,23] và +0,82 [0,33, 1,31]. Nhãn chỉ dùng cho phân tích này. Lợi thế tương đối nhỏ so với thiệt hại khi so với QG. Trên toàn gallery quy tắc chuyển 39,99% / 38,73% truy vấn. Trong số lần chuyển, 9,29% / 26,22% giúp tăng AP.

**Giới hạn thiết kế.** Giữa FP và QG, ngay cả chọn bằng nhãn chỉ thêm 0,76 / 4,52 điểm. Điều kiện +1 trên cả hai split đã không thể đạt ở Ext-1, có thể kiểm tra từ `ce_headroom` trước khi chạy. Quy tắc này vẫn kiểm tra được dự đoán về dấu. Kết quả âm cũng có khoảng nằm dưới 0 ở cả hai split và hai chiều gộp. Không dùng ngưỡng bất khả thi đó làm lý do duy nhất để loại. Đối chứng FP trong `mean_gain` thiên về chính FP do B được tạo bằng FP, nên không xem đó là phép xác minh độc lập.

## Quyết định nghiên cứu

Dừng tối ưu cách chuyển nguyên danh sách giữa FP và QG. Không ưu tiên bộ chọn 12/200/400 như đóng góp chính. So với QG, ngay cả quyết định hoàn hảo giữa QG và bộ chọn này chỉ tăng 1,67 và 4,70. Dư địa của toàn bộ 49 patch vẫn là kết quả chẩn đoán. Muốn mở lại hướng này cần dự đoán được trước khi xem nhãn cặp ảnh nào nên đổi thứ tự, rồi đo số lỗi sửa được trừ số lỗi mới ở cùng mức sử dụng patch và cùng tài nguyên. Kiểm tra trần của quyết định đó trên dữ liệu phát triển trước khi đầu tư thêm.

[Mã](patchstudy/ce_skew.py) · [Ext-1](patchstudy/ce_skew_1.json) · [Ext-2](patchstudy/ce_skew_2.json) · [Hiệu chỉnh Ext-1](patchstudy/ce_rate_1.json) · [Hiệu chỉnh Ext-2](patchstudy/ce_rate_2.json)
