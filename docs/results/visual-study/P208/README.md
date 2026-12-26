# P208 · Đếm đối thủ chung không vượt đối chứng dùng hạng

Loại Joint trên Sketchy Ext-1. Đây là ứng viên duy nhất trong [kế hoạch](plan.md). ProfileP đạt điểm cao nhất trong các đối chứng, được xem xét sau khi biết kết quả. Chưa đủ điều kiện chuyển giao. Một CLIP đóng băng, ảnh RGB, 14.179 sketch riêng lẻ, 17.100 photo giữ nguyên bản trùng, 32.875 token và một cosine. Không dùng điểm kết hợp hay huấn luyện.

|Biểu diễn|mAP|mAP@200|Δ so Best202 [CI95]|Lớp tăng|
|---|---:|---:|---|---:|
|CLIP|30.161|42.341|—|—|
|FP|69.159|77.421|—|—|
|Qproj|70.186|78.325|—|—|
|P01|70.326|78.678|—|—|
|Psham|70.353|78.495|—|—|
|RFP|75.318|77.222|—|—|
|UFP|73.031|75.095|—|—|
|VisualCross|67.661|76.276|—|—|
|Best202|76.763|79.489|—|—|
|Joint|76.602|78.426|-0.161 [-2.308, 1.650]|14|
|OnlyQ|75.046|78.278|-1.717 [-3.904, 0.163]|10|
|OnlyP|77.703|79.195|0.940 [0.332, 1.537]|18|
|Ranks|76.513|78.371|-0.250 [-2.519, 1.672]|14|
|RanksQ|74.917|78.221|-1.846 [-4.174, 0.156]|10|
|RanksP|77.703|79.203|0.940 [0.328, 1.539]|18|
|Profile|77.311|80.198|0.548 [-0.368, 1.413]|15|
|ProfileQ|76.581|79.406|-0.182 [-0.404, 0.062]|7|
|ProfileP|77.765|80.328|1.002 [0.175, 1.765]|19|
|JointRanks|76.684|78.432|-0.079 [-2.209, 1.720]|14|
|RanksJoint|76.425|78.332|-0.338 [-2.626, 1.595]|14|

## Kiểm tra dự đoán

Tám lớp đầu cho Joint hơn Best202 1,960 điểm. Đã xem 3.200 sketch khi [khóa kiểm tra bổ sung](rank-lock.md), loại cả tám lớp đầu khỏi kiểm tra này. Trên 9.459 sketch còn lại, Joint kém Best202 1,220 và chỉ hơn Ranks 0,128 [−0,042, 0,316]. Đạt B và điều kiện tương đương trong ±0,5 điểm. A trượt. Đây là kiểm tra nội bộ trong Ext-1 đã dùng phát triển. [Kết quả](rank-lock.json).

Trên toàn tập, Joint sửa 3.491.225.229 cặp nhưng làm hỏng 3.193.069.742 cặp so với Best202. Số ảnh đúng vào top 200 là 944.196, ra là 965.829. Đếm cặp ròng không dự báo được mAP. Phần đếm đối thủ so với Ranks chỉ thêm 0,089 [−0,083, 0,266]. [Cơ sở và tiền lệ](sources.md).

## Kết quả thăm dò ở photo

ProfileP giữ nguyên sketch và thứ tự token ở photo của Best202. Gán dãy độ lớn của Joint cho thứ tự đó. Đây là đối chứng được chú ý sau khi xem bảng. Cả hai dùng cùng encoder chữ. ProfileP hơn CLIP gốc 47,605 điểm, hơn Psham 7,413 và hơn Best202 1,002 [0,175, 1,765]. Chưa vượt ngưỡng 2 điểm. Các khoảng là bootstrap theo lớp 10.000 lượt seed 42, chưa hiệu chỉnh chọn nhiều hàng.

So với Best202, ProfileP sửa 3.570.808.144 cặp, làm hỏng 2.143.386.280. Có 788.276 ảnh đúng vào top 200 và 759.348 ra. AP tăng ở 5.126 sketch, giảm ở 9.053. Các ảnh bị CLIP gốc xếp sau hạng 1.000 đóng góp 0,925 [0,262, 1,557] trong 1,002 điểm tăng. So với OnlyP dùng cùng dãy độ lớn nhưng thay thứ tự photo, ProfileP chỉ hơn 0,063 [−0,443, 0,494] ở mAP và hơn 1,134 [0,835, 1,449] ở mAP@200.

Hạng trung bình của ảnh nguồn trong lớp xấu đi 13,24 bậc [4,79, 23,53]. Xác suất thắng ảnh cùng lớp giảm 1,919 điểm. Trong 5.126 sketch tăng AP có 2.800 ảnh nguồn tụt hạng (54,62%). Ở 9.053 sketch giảm AP, con số là 4.962 (54,81%). Hai hiệu ứng trung bình ngược chiều chưa đủ chứng minh đánh đổi trên từng sketch. [Đối chứng photo](photo-test.json) · [Giao theo sketch](overlap.json).

Hai phần chạy kết thúc thành công, chín hàng mốc khớp từng truy vấn. Ở thứ tự gallery gốc giữ nguyên KD. Khi đảo gallery, điểm khớp sau khi căn ID nhưng có sai khác khi phá hòa. Chênh lệch tuyệt đối lớn nhất của chỉ số ghi trong kiểm tra là 2,22 × 10⁻¹⁶. [Biên bản](validation.json) · [Chuyển hạng](paired.json).
