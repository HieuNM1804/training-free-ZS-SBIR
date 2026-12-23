# Vì sao giữ đủ kỳ vọng vẫn mất mAP?

22/12/2026 · Hậu kiểm sau khi [MVP 1.025 chiều](role_moments.txt) giảm ở 25 lớp · `research/dual-role-moments` nền `4922e206` · Ext‑1 phát triển, T4. Không đề xuất thêm phương pháp. Chỉ phân tích hai bảng xếp hạng đã chấm.

Gọi P=QQᵀ là phép chiếu lên không gian hai vai trò. Với một cặp có hai mã tên a,b không âm, điểm gốc Z=aᵀb. Điểm nén H=aᵀPb. Tách H=D+O, với D là phần trùng chính xác tên theo đường chéo P và O là đóng góp có dấu của mọi cặp tên khác nhau. Luôn có 0≤D≤Z vì 0≤Pᵢᵢ≤1. Do đó **mọi tăng điểm H>Z đòi hỏi O dương**. Chỉ H và Z có thứ hạng, không dùng D hoặc O làm cách chấm. Cố định thang tự nhiên của phép chiếu và hằng số chung μmin như lần chấm gốc.

Dùng cách hạch toán chính xác từng photo âm tại cùng mức recall j như [phép đo trước](radial_crossing.md). r và s là hai hạng của ảnh đúng thứ j theo Z và H, M là tổng ảnh đúng lớp. Mỗi ảnh sai tiến từ sau lên trước vị trí này làm mất j/(Mrs) điểm AP, đi xuống làm tăng cùng lượng. Cộng tất cả các j bị vượt, cho ra một số có dấu cho mỗi ảnh âm. Sử dụng đúng thứ tự evaluator, không loại điểm bằng nhau. Xác nhận tổng có dấu bằng AP(Z)−AP(H).

Kiểm định chính là phần mất ròng từ ảnh âm có H>Z chiếm quá nửa mức mất toàn bộ, CI95 cho chênh dương. Để loại nhiễu điểm hòa, yêu cầu H>Z sau phép biến đổi float32 của evaluator. Đo phần do các ảnh có O>D, tương đương hơn nửa điểm H đến từ cặp khác tên. Đối chiếu O>D ở những ảnh âm thực sự gây mất và ở ảnh âm cùng lớp có Z gần nhất theo log tỉ số, giữ Z và H gốc. Không dùng cùng ảnh. Nếu trùng nội dung, giữ đối chứng trùng đúng như dữ liệu. Ghép trong từng truy vấn và lớp âm có tối thiểu hai photo. Trường hợp Z=0 kiểm tra riêng. Ghép sau khi đã quan sát mức mất có thể thiên lệch, không xem là chứng minh nhân quả.

Báo phần tăng và mất riêng, tỷ lệ ảnh dương và âm có H>Z, tỷ lệ có H âm. Chạy cùng phép đo ở đối chứng hoán vị seed 42. Kiểm tra đồng nhất thức khi đầu vào là ma trận ngẫu nhiên, trực tiếp trên các điểm CPU giả và đối chứng thứ hạng, kiểm tra khớp AP theo lớp. Khoảng 95% ghép theo 25 lớp, 5.000 lần seed 42. Hướng nén dừng sau phép hậu kiểm. Không sửa trọng số, không tăng số chiều.
