# P86 · Phần AP mất ở những cặp mà cả CLIP và Z xếp sai

[Thiết kế đã ghi trước](../.method-worktrees/shared-prompt-error/docs/results/one-sketch/pilot86.md) · [Bảng đo](../.method-worktrees/shared-prompt-error/docs/results/one-sketch/report86.verified.txt) · [25 lớp](../.method-worktrees/shared-prompt-error/docs/results/one-sketch/class86.csv)

Sketchy Ext-1 unseen, 14.179 sketch × 17.100 photo. Phân tích sau khi chấm độc lập. Gọi r là hạng trong Z, R là số ảnh đúng. Mỗi ảnh sai đứng trước ảnh đúng đóng góp 1/(rR) vào 1−AP. Tổng mỗi cột dưới đây tính theo điểm phần trăm AP. Chỉ tính là cùng sai khi cả hai điểm KD của ảnh sai cao hơn ảnh đúng một cách nghiêm ngặt.

|Hạng ảnh đúng trong Z|CLIP và Z cùng sai|CLIP đúng, Z sai|CLIP hòa, Z sai|Z hòa có ảnh sai đứng trước|
|---|---:|---:|---:|---:|
|1–200|0,4693|0,4372|0,000001|0,0008|
|201–1.000|3,4524|2,7077|0,000005|0,0073|
|Sau 1.000|11,2887|6,4851|0,000011|0,0503|

Sau hạng 200, 14,7412/23,9916 điểm mất thuộc cặp cùng sai, 61,44% (95%: 55,67–66,98%; bootstrap 25 lớp, 10.000 lần, seed 42). 18/25 lớp vượt 50%. Tỷ lệ mất không phải mức có thể lấy lại. Trong cùng vùng này có 2.932.331.921 bộ ba mà CLIP đúng và Z sai, tương ứng 9,1928 điểm. Không gán chúng cho lỗi CLIP. Trên toàn bảng, 28.118.866.409 cặp chuyển sai thành đúng nghiêm ngặt, 2.936.817.719 theo chiều ngược lại khi chuyển CLIP sang Z.

**Đối chứng prompt, cùng câu cho mọi lớp.** CLIP trực tiếp 30,160710. Chuyển so với Z dưới đây theo hạng KD, có thể gồm hòa. Đếm riêng cặp ảnh đúng–sai và lượt ảnh đúng đi qua mốc 200, cộng trên 14.179 truy vấn.

|Hậu tố sketch|mAP|Δ mAP|Cặp sửa|Cặp hỏng|Vào 200|Ra 200|
|---|---:|---:|---:|---:|---:|---:|
|Z|75,1010|0|0|0|0|0|
|showing the outline|74,0571|−1,0439|1.883.309.129|2.910.295.719|232.328|264.581|
|showing the whole subject|74,2342|−0,8668|1.247.908.115|1.982.083.627|199.275|230.187|
|showing the background|73,5480|−1,5530|1.496.832.578|2.245.423.049|225.874|282.872|

Bác dự đoán về hậu tố đường bao: không hơn Z, cũng không hơn mô tả toàn vật. Chưa xác định nguyên nhân của lỗi chung. [Đối chứng gộp](p86-evaluator/within86.observed.txt) cho tỷ lệ trùng theo số cặp sau 200 là 64,05% so với nền cùng sketch và dải hạng 46,13%. [P89](P89-independent-review.md) cần giữ riêng từng ảnh đúng và từng lớp sai.

Chỉ chẩn đoán: thứ hạng cố định A/ABA/BA khớp, nhưng đảo gallery có thay đổi do hòa. [Đối chiếu P32](p86-evaluator/cross32.observed.txt): 19/14.179 truy vấn Z lệch AP@all, lớn nhất 0,001328 điểm phần trăm; P@100, AP@200, số đúng top 200 khớp từng truy vấn. Không dùng làm kết quả chuyển giao.
