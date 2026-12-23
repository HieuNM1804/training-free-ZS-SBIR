# Một bản vẽ khó ngay trong miền sketch có bất lợi thêm khi gặp photo?

22/12/2026 · Sketchy Ext‑1 phát triển · `research/matched-domain-contrast` trên `4922e206` · T4 · [Kế hoạch](role_domainswap-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_domainswap.py) · [Fixed-prefix](../../../experiments/ext1_pair_replay/role_domainswap_fixed.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/check_role_domainswap.py) · [Báo cáo CPU](../../../experiments/ext1_pair_replay/role_domainswap_report.py) · [Bảng kết quả](role_domainswap.txt).

**Có thêm bất lợi khi đổi miền đối chiếu.** Với R, chênh lệch giữa hai sketch cùng nguồn có tỷ phần năng lượng biến thiên theo vị trí ρ cao và thấp đạt 5,98 điểm khi so với sketch. Trên đúng các vật thể đó biểu diễn bằng photo, chênh tăng thêm 2,75 điểm. Cả hai hiệu ứng xuất hiện ở fixed-prefix. Đây là mối liên hệ quan sát. Việc [chỉnh trực tiếp ρ](role_readspread.md) không cải thiện chênh AP như dự đoán nếu chỉ thiếu độ lớn.

## Tách độ khó chung và mức thay đổi khi chuyển miền

Dùng 14.179 sketch, 2.500 photo có sketch, đều 100 nguồn mỗi lớp. Tính vector độc lập từng ảnh. Với mỗi truy vấn, chấm xong mới gán trọng số phân tích. Mỗi nguồn khác đóng góp khối lượng một, chia đều cho các bản vẽ nếu xét miền sketch. Nguồn của truy vấn có trọng số 0. Mỗi bên có 99 nguồn cùng lớp và 2.400 nguồn khác lớp. A là trung bình precision có trọng số tại ngưỡng của từng mục dương, tính chung các điểm bằng nhau. Dùng A × 100 để chẩn đoán. Mọi mAP chính thức chấm riêng trên đủ 17.100 photo có giữ trùng.

Chữ đầu chỉ truy vấn và chữ sau chỉ đối tượng đối chiếu, S là sketch và P là photo. Chênh A tính giữa hai bản vẽ theo chiều ρ cao trừ thấp trong từng cặp, sau đó cân đều cặp trong nguồn, nguồn trong lớp và 25 lớp. Mẫu chính có 2.193 cặp từ 1.390 nguồn, cùng số ô lặp nội dung trong ảnh. Các nguồn đủ điều kiện vẫn phủ 25 lớp.

| Các cặp cùng số ô lặp | Chênh SS | Chênh SP | Phần tăng SP − SS [CI95] | Lớp dương ở cột trước |
|---|---:|---:|---:|---:|
| Fixed-prefix |6,583|9,623|+3,040 [1,646, 4,732]|22/25|
| R |5,983|8,736|+2,753 [1,567, 4,175]|21/25|
| R trừ fixed-prefix |−0,600|−0,887|−0,286 [−0,686, 0,094]|10/25|

Dùng cả 35.852 cặp, phần tăng tương ứng là 1,969 [1,047, 2,910] và 1,760 [0,884, 2,658]. Hai nhóm lồng nhau. Cả hai cách đọc chia sẻ phần lớn mô hình. Chưa thể khẳng định R làm giảm riêng phần tăng thêm. Mức 2,753 là hiệu giữa hai độ chênh, không ước lượng trực tiếp mAP có thể phục hồi hoặc mức giảm tuyệt đối của riêng nhóm ρ thấp.

## Bốn quan hệ có cùng tập danh tính

| A × 100 | SS | SP | PS | PP | (SS + PP − SP − PS)/2 [CI95] |
|---|---:|---:|---:|---:|---:|
| Fixed-prefix |70,273|72,757|76,508|91,640|6,324 [3,963, 8,838]|
| R |71,625|76,264|78,476|93,350|5,117 [3,130, 7,335]|
| R trừ fixed-prefix |+1,351|+3,508|+1,968|+1,710|−1,207 [−1,869, −0,616]|

Tương tác dương ở cả hai cách đọc. Tuy nhiên với R, một sketch tìm ảnh cùng lớp **dễ hơn** khi đối chiếu với photo so với sketch, SP − SS là +4,640 [1,695, 7,414]. Truy vấn photo thì PP − PS là +14,874 [10,696, 19,762]. Vì vậy không suy ra rằng tra khác miền luôn kém hơn tra cùng miền. Việc thay miền đối chiếu làm thay đổi cả khả năng phân biệt và độ chênh giữa các bản vẽ.

## Đối chiếu hình học

Thay A bằng biên tuyến tính L là tích vô hướng trung bình với nguồn cùng lớp khác danh tính trừ trung bình với nguồn khác lớp. Nếu dᵢ là hiệu giữa trung bình vector sketch và vector photo cùng nguồn i, tác động tương tác trên L bằng nửa chênh giữa trung bình dᵢᵀdⱼ với cặp cùng lớp khác nguồn và cặp khác lớp. Phép tính thứ hai làm độc lập với xếp hạng. Trong trung bình đều của tất cả các lớp, dịch chuyển toàn bộ một miền bằng một vector chung sau chuẩn hóa sẽ triệt tiêu trong hiệu này. Từng lớp riêng lẻ và mẫu bootstrap đổi trọng số có thể vẫn nhạy với dịch chuyển. Kiểm thử tensor giả phát hiện và xác nhận giới hạn đó.

| L × 100 | SS | SP | PS | PP | Tương tác |
|---|---:|---:|---:|---:|---:|
| Fixed-prefix |39,195|33,940|33,940|47,302|9,309|
| R |27,625|20,756|20,756|34,217|10,165|

Từ fixed-prefix sang R, tương tác tuyến tính **tăng** 0,856 [0,127, 1,592], trong khi tương tác thứ hạng **giảm** 1,207. Biên SP giảm ở cả 25 lớp dù A của SP tăng ở 22 lớp. Hai biểu diễn khác chiều và thang phân bố tích vô hướng. Không suy ra sai lệch nội dung tăng chỉ từ độ lớn của L. Kết quả bác bỏ việc dùng duy nhất mức tăng biên trung bình thô để chọn giữa hai cách đọc này.

## Kiểm chứng và giới hạn

- Tái lập đúng từng AP và P@100 đã lưu ở cả hai cách đọc. mAP@all của R là 72,526, fixed-prefix là 69,159. Chênh evaluator gốc trên các hàng đối chiếu tối đa 1,79 × 10⁻⁷. Sai số tính lại tương tác tuyến tính dưới 4 × 10⁻⁹. Trọng số từng nguồn, đồng điểm, hoán vị và nguồn trùng được kiểm tra trên tensor giả.
- Khoảng 95% bootstrap ghép 25 lớp truy vấn, giữ tập đối chiếu, 5.000 lần seed 42. Chỉ dùng ID, ρ và số patch lặp để phân tích. Mỗi sketch được trích xuất độc lập. Ảnh nguồn có sketch chưa chắc đại diện toàn bộ gallery. Số bản vẽ khác nhau mỗi nguồn có thể ảnh hưởng thống kê phi tuyến dù tổng trọng số được cân bằng. Không suy rộng tới bộ khác.
- [R](role_domainswap.npz) · [Fixed-prefix](role_domainswap_fixed.npz) · [So sánh nhiều đầu đọc](role_signaltransfer.md) · [Tái lập](role_address_replay.md)
