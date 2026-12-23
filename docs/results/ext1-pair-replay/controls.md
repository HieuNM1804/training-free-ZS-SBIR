# Đối chứng sau khi đề xuất ba hướng

Chỉ Sketchy Ext‑1 zero-data, ViT-B/32 đóng băng. Các phép chẩn đoán không thay đổi biểu diễn hoặc thứ hạng. Mọi khoảng 95% dưới đây dùng 5.000 bootstrap theo lớp và có điều kiện trên mẫu đã lấy. Hai seed dùng chung tập ảnh.

## 1. Ép đẳng cự có nguy cơ làm mất phân biệt

[Xem đối chứng ảnh đúng và sai](geometry.md). Biến dạng lớn đi kèm giảm chi phí ảnh sai ở 21/25 lớp. Sau ghép theo cả độ đổi tỷ lệ và dịch tâm, hai vai trò cho dấu ngược nhau. Hạ ưu tiên can thiệp đẳng cự trên toàn bộ photo.

## 2. Địa chỉ attention có thông tin, nhưng gần nét chưa đủ

Trong [2.225 cặp cùng nguồn và cùng số ô phẳng](flat-cost.txt), bản vẽ có attention lên ô phẳng lớn hơn mất thêm 4,318 điểm AP, riêng A chiếm 3,682. Khi độ chênh có dấu giữa số ô hiệu dụng của attention và của nét giảm, 699 cặp cho kết quả đảo chiều, giảm 3,661 điểm mất. Hiệu có dấu giảm không nhất thiết là trị tuyệt đối giảm. Các cặp dùng trọng số bằng nhau trong nguồn rồi các nguồn có trọng số bằng nhau.

[Phép đo một bước trên 14.179 sketch](address.txt) cho TV giữa đích dựa trên trọng số thực và đích dựa trên phân phối đều bằng 0,0234. Hoán vị trọng số trong các ô phẳng 32 lần cho 0,0097. Khoảng cách đến phân bố nét giảm 0,0060 so với hoán vị. Tuy nhiên trong các cặp trên, TV thực cao hơn đi kèm tăng chi phí A chỉ 0,406 điểm [−1,449, 2,378]. Với TV thực trừ TV hoán vị, chênh lệch chi phí A là −2,534 [−4,329, −0,710]. Không có cơ sở dùng độ gần nét để dự đoán lợi ích retrieval. Đây là phép đo trước hấp thụ nhiều bước.

[Khi tính đến toàn bộ đường đi](escape.md), đổi vị trí xuất phát trên ô phẳng cho TV đầu vào trung bình 0,114332 nhưng TV ở đích chỉ nằm trong [0,002078, 0,002084]. TV đích theo tỷ trọng A còn [0,001844, 0,001849]. Cả hai kết quả đã nhân khối lượng attention thực. Hạ ưu tiên giải thích qua địa chỉ. Phép kiểm tra này giữ nguyên xác suất chuyển nên chưa loại trừ tác dụng của việc chọn đích theo nội dung sketch.

## 3. Quan hệ giữa phổ và đảo hạng

Giữ nguyên sketch q, photo đúng p và photo sai n vượt p. Với G là ma trận tích vô hướng chéo giữa 49 đóng góp patch, đo C bằng tổng bình phương tỷ trọng năng lượng của các giá trị kỳ dị. Đặt D(q) = C(q,n) − C(q,p). D dương nghĩa là quan hệ với ảnh sai tập trung vào ít hướng hơn. Không dùng C để chấm điểm.

[Đối chứng đầu tiên](rank-report.txt) cho D trung bình nhóm B bằng 0,01995 [−0,00406, 0,04202] và C bằng 0,07386 [0,05135, 0,09323]. So n với ảnh m cùng lớp n, đầu tiên đứng sau p, chênh lệch là 0,04009 ở B và 0,05259 ở C. Đối chứng m giữ được lần lượt 98,87% và 98,45% chi phí. Chọn m theo thứ hạng nên chưa loại được ảnh hưởng của chính cosine.

[Đổi bản vẽ, giữ nguyên cặp ảnh](redraw.txt). Với r cùng nguồn q, tính các đại lượng sau trên lỗi của q, trung bình hai lần lấy mẫu 46 và 47.

| Nhóm | D(q) − D(r) | D giảm | D đổi từ dương sang âm |
|---|---:|---:|---:|
| A | +0,1522 [0,1197, 0,1865] | 79,28% | 37,68% |
| B | −0,0219 [−0,0286, −0,0158] | 44,74% | 11,54% |
| C | −0,0138 [−0,0175, −0,0099] | 46,31% | 9,52% |
| D | +0,0991 [0,0731, 0,1200] | 72,75% | 31,90% |

A và D chứa các trường hợp r sửa lỗi theo định nghĩa. Các tỷ lệ được tính theo khối lượng AP gốc. Hai lần lấy mẫu cho Δ ở A là 0,15179 và 0,15263. D giảm khi r sửa lỗi vẫn có thể chỉ vì cosine tăng với ảnh đúng. Cần đối chứng độ mạnh của tín hiệu toàn cục trước khi diễn giải đa hướng như cơ chế. Không dùng r để truy hồi.

## 4. Khi giữ gần bằng cosine, dấu của hiệu ứng thay đổi

[Đối chứng hai phía](margin.txt) lấy hai photo sai sát photo đúng p tại cùng q. Nội suy độ tập trung C tại cosine của p. Trong giới hạn chênh cosine ≤ 0,001 ở cả hai phía, mẫu bao phủ 94,64% khối lượng mất AP. Hiệu C của đối thủ trừ C của p là −0,01717 [−0,04080, +0,00218]. Dự đoán đối thủ tập trung cao hơn chưa được hỗ trợ.

[Giữ cả lớp đối thủ](matched.txt) có hai phía cho 98,92% khối lượng mất. Trên cùng mẫu, hiệu gốc +0,02013 thành −0,01566 [−0,03765, +0,00268]. Phân nhóm gốc cho hiệu A −0,01881, B −0,02057, C +0,01974 và D +0,02222. Đây là phân tích thăm dò sau khi xem kết quả gộp. Gán nhóm từ cặp cũ có thể gây nhiễu.

[Phân nhóm lại](exact.txt) dùng đúng đối thủ h cùng lớp n sát phía trên p, giữ trọng số lỗi gốc. Có 20,11% khối lượng đổi nhóm. Với hiệu trong từng nhóm ký hiệu d, xét (dC + dD − dA − dB)/2. Đây là chênh lệch giữa tình huống photo xếp sai và đúng, cho hai trạng thái của bản vẽ lại trọng số bằng nhau. Đơn vị là độ tập trung phổ, không phải điểm mAP.

| Điều kiện | Đúng nguồn | Nguồn khác cùng lớp | Đúng nguồn trừ nguồn khác, CI 95% |
|---|---:|---:|---:|
| Tất cả h | +0,04149 | +0,04360 | −0,00212 [−0,00591, +0,00369] |
| h cách p ≤ 0,001, phủ 76,77% | +0,04339 | +0,04620 | −0,00281 [−0,00648, +0,00279] |
| n ban đầu | +0,04505 | +0,04650 | −0,00145 [−0,00641, +0,00612] |

Không đủ bằng chứng cho ưu thế riêng của photo nguồn. Độ khó chung của cặp ảnh trong lớp vẫn là một giải thích hợp lý. Chỉ dùng một nguồn thay thế mỗi truy vấn ở bước này. Không suy ra hai nguồn tương đương thống kê. Không dùng kết quả này để phủ nhận các hiệu ứng khác liên quan đến nguồn. Hạ ưu tiên giả thuyết phạt ảnh có phổ tập trung toàn cục.

