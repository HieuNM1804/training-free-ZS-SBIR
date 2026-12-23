# Ảnh nguồn có thực sự bị đẩy xuống?

23/12/2026 · Sketchy Ext‑1 phát triển, ViT‑B/32 đóng băng. Nhánh `research/adjacent-attention-order` trên `4922e206`. Kaggle 2 T4. AP và P@100 trùng từng truy vấn với đầu đọc gốc. 14.179 sketch, 17.100 photo kể cả trùng, 2.500 nguồn, 25 lớp. Khoảng 95% ghép theo lớp, 5.000 lượt seed 42 và gallery cố định. Nhãn chỉ phục vụ chẩn đoán sau chấm.

| Đầu đọc | mAP | Nguồn thắng ảnh nguồn khác cùng lớp | Số ảnh sai lớp trước nguồn | Trước 1 trong 99 nguồn khác, trung bình | Precision tại hạng nguồn |
|---|---:|---:|---:|---:|---:|
| B1 |68,80|58,10%|753|974|72,32%|
| W₀ |74,59|54,45%|611|693|76,68%|
| Z |75,10|55,32%|596|698|77,94%|

[Đối chứng truy vấn](role_jointloss.txt). B1 → W₀ có 38,90% sketch tăng AP nhưng giảm thắng nguồn, 31,22% tăng cả hai. Tần suất đầu vượt kỳ vọng hoán vị chính xác trong lớp 0,044 điểm phần trăm [−0,372, 0,457]. Không suy ra tính độc lập. Tương quan thay đổi liên tục sau trừ trung bình trong lớp là −0,025. Khoảng của dòng corr scaled dùng độ lệch chuẩn cố định.

[16 trạng thái](role_gaprun.txt). Gọi k là số ảnh sai đứng trước một ảnh đúng. Nếu hai ảnh đúng có cùng k, đổi chỗ chúng bảo toàn toàn bộ dãy nhãn. Cho hòa ở những cặp này, mức giảm thắng nguồn vẫn còn 3,06 trong 3,65 điểm phần trăm ở W₀ và 2,32 trong 2,78 ở Z. Riêng dãy giá trị photo giải thích −2,57 sau cho hòa trong tổng −2,95. So với tính thắng thô có xử lý hòa, dùng thứ tự evaluator thay đổi trung bình mỗi trạng thái dưới 0,001 điểm phần trăm.

Chênh k nguồn so B1 là −142 [−323, +30] ở W₀ và −157 [−304, −34] ở Z. Chênh precision ngay hạng nguồn tăng +4,36 [0,85, 7,68] và +5,63 [1,71, 10,38] điểm phần trăm. Giá trị này không đo tỷ lệ top 1 chính xác. [Kiểm tra dư địa](role_headroom.txt) bác bỏ giả định chỉ xóa đều một tỷ lệ lỗi cũ. Tỷ số tổng k nguồn trên tổng k đối chứng từ 0,773 lên 0,881 và 0,853. Lỗi mới có thể tạo ra hiện tượng này.

## Lợi thế tương đối giảm vì đâu?

[Đếm cặp trên GPU](../../../experiments/ext1_pair_replay/role_brenew.py) · [Bảng sửa và tạo mới](role_renew.txt) · [Đối chứng sau khi xem bảng sửa lỗi](role_exchangefloor-plan.md) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_exchangefloor_report.py) · [Kết quả](role_exchangefloor.txt).

Nếu mỗi cặp xếp sai có xác suất f được sửa và mỗi cặp đúng có xác suất e bị đảo sai, số lỗi kỳ vọng sau thay đổi là (1−f−e)k+Ne, với N ảnh sai lớp. Ngay cả khi ảnh nguồn và các ảnh khác có cùng f và e, lợi thế về số lỗi của nguồn vẫn thu hẹp theo hệ số 1−f−e. Ước lượng f và e từ 99 ảnh đối chứng. Không giả định các cặp độc lập để tính kỳ vọng.

| Đổi từ B1 | Mức thu hẹp thực | Dự đoán gộp | Dư gộp [CI95] | Dư khi ước lượng riêng từng sketch [CI95] |
|---|---:|---:|---:|---:|
| W₀ |138,4|135,1|+3,4 [−46,0, 44,4]|−18,3 [−66,3, 17,4]|
| Z |117,9|129,7|−11,8 [−51,5, 21,8]|−32,0 [−73,8, 3,0]|

11 sketch có đối chứng không mắc lỗi cũ nên dùng f theo lớp. Khoảng chứa 0 không chứng minh tương đương. Mô hình giải thích khoảng cách theo k, không dự đoán được xác suất thắng giữa hai ảnh đúng. Chưa có cơ sở quy mức giảm thắng nguồn cho mất hình dạng.

Trên toàn gallery, mỗi cặp sai trước một ảnh đúng hạng r đóng góp 1/(r × số ảnh đúng) vào 1−AP. Z sửa 18,74 điểm và tạo lỗi mới trị giá 10,14 điểm, các cặp vẫn sai ở cả hai cách đọc đổi trọng số theo hạng làm giảm 2,30 điểm. W₀ tương ứng +19,28, −10,59 và −2,91. Đây là phân rã số học theo từng truy vấn. Chưa thể diễn giải 10,14 là phần mAP có thể thu hồi độc lập.

## Mẫu số softmax có giải thích đa số chi phí lỗi mới?

[Thiết kế trước khi chạy](role_newden-plan.md) · [Mã Kaggle](../../../experiments/ext1_pair_replay/role_bnewden.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_newden_report.py) · [Thống kê](role_newden.txt). Chỉ xét cặp ảnh đúng và sai bị đảo thứ tự giữa B1 và đầu đọc mới. Đây là kiểm tra sau chấm. Với logit photo l, điểm chẩn đoán là log tích vô hướng của hai phân bố cộng logsumexp(l) trừ trung bình l. Kiểm tra lại với trung vị. Điểm và hạng chuẩn giữ nguyên cho cả hai đầu đọc. Mỗi cặp có trọng số theo AP của đầu đọc đã xếp sai nó.

| Hệ | Tỷ lệ chi phí lỗi mới sẽ được sửa [CI95] | Tỷ lệ chi phí lỗi đã sửa sẽ mất lại [CI95] | Sửa mới | Mất lại |
|---|---:|---:|---:|---:|
| W₀ |40,89% [29,57, 57,51]|44,35% [32,34, 57,38]|4,33|8,55|
| Z |26,46% [22,31, 30,50]|18,59% [15,30, 23,01]|2,68|3,48|

Không vượt ngưỡng 50% đã định. Với trung vị, cột đầu là 41,04% và 26,87%. Chênh giữa hai cột cuối không phải mức thay đổi mAP của một hệ truy hồi. Có những cặp không thay đổi giữa B1 và đầu đọc mới vẫn có thể bị đảo khi bỏ mẫu số, và trọng số AP cũng có thể đổi. Không thử điều chỉnh hệ số. [Đối chứng trước](competition_loss.md) đã bác bỏ bỏ mẫu số toàn cục trên W₀. Lần này bổ sung tập cặp chuyển trạng thái và Z dùng riêng một từ điển. Chưa định danh được cơ chế gây lỗi trong phần còn lại.
