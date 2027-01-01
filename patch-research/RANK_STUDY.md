# Khi nào thứ hạng của từ là dấu hiệu của một lỗi có thể sửa?

## Kế hoạch trước khi đo liên hệ trong nhóm

Đã xem hai split và các kết quả `ce_dominant`, `ce_contest`. Đây là nghiên cứu thăm dò tiếp theo trên dữ liệu đã dùng. Chưa chọn phương pháp mới. Giữ cố định Q, G và 200 ảnh lân cận. Đặt w là từ đóng góp nhiều nhất vào điểm trung bình của 200 ảnh đầu. X là log cơ số 2 của hạng w theo sketch.

Nếu gallery áp đảo một tín hiệu yếu của sketch, khi X lớn hơn thì (H1) P@200 phải thấp hơn và (H2) bỏ đúng w phải có lợi hơn về AP. Một giải thích khác là nhóm sai có nhiều lớp khó hoặc từ đa nghĩa. Đo độ dốc trên toàn bộ sketch, sau khi trừ trung bình theo lớp, rồi theo cặp (lớp, w). Báo độ phủ có biến thiên X, số lớp, khoảng 95% lấy mẫu lại lớp 10.000 lần với seed 42. Giữ nguyên từng nhóm trong mỗi lần lấy mẫu. Báo thêm tỉ lệ cặp có cùng lớp và từ giữa nhóm P@200 dưới 10 và từ 90 trở lên. Nếu ít nhóm chồng lấn, không suy diễn từ độ dốc cho hai cực.

## Kiểm tra dùng lại gallery

Chia ngẫu nhiên gallery thành hai nửa bằng seed 42 trước khi truy cập nhãn. Lập chỉ mục riêng, mỗi ảnh có 100 lân cận trong cùng nửa. Lấy w và X từ 100 kết quả đầu nửa A, đo P@100 và thay đổi AP khi bỏ w trên nửa B. Đổi vai hai nửa. Với Ext-1 dùng AP toàn nửa. Với Ext-2 dùng AP@100 để giữ gần tỉ lệ cắt. Đây là kiểm tra chẩn đoán, không so trực tiếp với bảng chính. Không coi hai chiều là hai tập dữ liệu độc lập.

Giữ giả thuyết làm cơ sở cho nghiên cứu tiếp nếu các độ dốc trong cùng lớp và từ đều đúng dấu, khoảng theo lớp không chứa 0 ở hai split, kể cả khi tách gallery. Nếu không, dừng dùng hạng làm căn cứ sửa điểm. H2 kiểm tra can thiệp loại từ ở đầu ra, không xác định nguyên nhân bên trong CLIP. Ngay cả khi cả hai qua kiểm tra cũng cần một quy tắc khả dụng không dùng nhãn và đối chứng trên tập chưa xem.

## Điều kiện đảo hạng

Gọi $q$ là phân bố từ của sketch và $p_i$ là phân bố từ đã lập chỉ mục cho ảnh $i$. Tách một từ $w$ khỏi điểm số

$$s_i = q_w p_{iw} + r_i, \qquad r_i=\sum_{u\ne w}q_u p_{iu}.$$

Với ảnh đúng $i$ và ảnh sai $j$, bỏ từ $w$ sửa một nghịch thế nghiêm ngặt khi và chỉ khi

$$0 < r_i-r_j < q_w(p_{jw}-p_{iw}).$$

Bất đẳng thức trái đòi phần còn lại ủng hộ ảnh đúng. Bất đẳng thức phải đòi từ bị bỏ đã lấn át phần còn lại về phía ảnh sai. Đổi vai hai ảnh cho điều kiện gây hại. Hạng của $w$ trong sketch không xác định dấu của hai vế. Trường hợp hòa cần quy tắc xử lý đồng hạng. AP còn phụ thuộc vị trí đảo hạng và ngưỡng cắt, do đó chấm lại toàn bộ danh sách.

## Kết quả

Kế hoạch được lưu ở `e9043fd3` sau khám phá ban đầu và trước khi chạy `ce_matched.py`. Đặt $D=AP_{bỏ\ w}-AP_{gốc}$. Hệ số dưới đây là chênh lệch ước tính theo điểm phần trăm khi số thứ tự của từ tăng gấp đôi, chẳng hạn từ 5 lên 10. Mỗi dòng đã trừ trung bình theo cặp lớp và từ. Hai cột cuối ghi ước lượng và khoảng bootstrap 95%.

| Split | Chọn từ → chấm | Sketch có biến thiên trong nhóm | Nhóm | H1 · Precision | H2 · D |
|---|---|---:|---:|---:|---:|
| Ext-1 | Toàn bộ | 13862 | 395 | -0.43 [-0.58, -0.30] | -4.17 [-5.30, -2.96] |
| Ext-1 | A → B | 13838 | 383 | -0.51 [-0.68, -0.36] | -4.21 [-5.36, -2.98] |
| Ext-1 | B → A | 13850 | 387 | -0.52 [-0.70, -0.33] | -4.03 [-5.14, -2.85] |
| Ext-2 | Toàn bộ | 12379 | 335 | -0.42 [-0.72, -0.12] | -3.46 [-4.64, -2.27] |
| Ext-2 | A → B | 12366 | 337 | -0.62 [-0.94, -0.28] | -3.11 [-4.31, -1.90] |
| Ext-2 | B → A | 12379 | 344 | -0.60 [-0.94, -0.23] | -3.37 [-4.41, -2.30] |

## Quyết định

H1 đúng dấu, nhưng độ dốc thô −6,78 / −6,10 chỉ còn −0,43 / −0,42 trong cùng lớp và từ. H2 sai dấu ở cả sáu phép đo. Với cùng lớp và từ, khi số thứ tự tăng gấp đôi, lợi ích của việc bỏ từ giảm trung bình 4,17 / 3,46 điểm AP theo mô hình tuyến tính. Đây là chênh lệch của hiệu ứng bỏ từ giữa các sketch, không phải lượng AP mất do xóa một từ trên mọi sketch. Dừng dùng thứ hạng làm căn cứ loại từ.

Trên gallery đầy đủ, chỉ 1/2.102 và 66/2.527 sketch có P@200 dưới 10% thuộc nhóm lớp và từ cũng chứa sketch có P@200 từ 90% trở lên. Tương ứng có 1 và 3 nhóm như vậy. Hai cực hầu như không so trực tiếp được. Từ chi phối cũng do chính kết quả xếp hạng xác định. Việc điều kiện hóa theo từ có thể tạo sai lệch chọn mẫu. Tách gallery chỉ kiểm tra việc dùng lại ảnh. Chưa xác định được nguyên nhân nội tại của CLIP.

## Kiểm chứng

Tính lại hệ số từ các hiệu giữa từng cặp sketch trong nhóm, chia tổng tích chéo của mỗi nhóm cho kích thước nhóm. Sai lệch với cách trừ trung bình dưới 0,00001. Khi lần lượt loại một lớp, H2 vẫn âm. Đặt trọng số từ về 0 trước nhân ma trận thay vì trừ sau nhân làm hệ số H2 thành −4,168 và −3,457. Sai lệch tuyệt đối trung bình của AP sau xóa là 0,0071 và 0,0016, tối đa 1,27 và 1,41 điểm do sai số số học.

Xem [phân tích Ext-1](patchstudy/ce_matched_1.json), [Ext-2](patchstudy/ce_matched_2.json), [kiểm tra Ext-1](patchstudy/ce_verify_1.json) và [Ext-2](patchstudy/ce_verify_2.json). Hướng dẫn chạy trong [báo cáo tổng](COUNTEREVIDENCE.md).
