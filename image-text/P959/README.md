# P959 · Cùng từ đóng góp mạnh nhất có giải thích lỗi chính?

Mẫu P930. N49 sketch, F49 photo và 32.875 từ. Giữ nguyên tích vô hướng. Mỗi ảnh đúng ở hạng r trong tập chấm có một phần thiệt hại 1/(rH) cho từng ảnh sai xếp trên, H là số ảnh đúng trong cutoff. Nếu H bằng 0, ghi riêng toàn bộ phần mất. Gọi j là chỉ số có tích hai xác suất lớn nhất ở mỗi cặp sketch–photo. Tách phần mất theo j của hai photo. Bao gồm hoà được sắp theo thứ tự KD. Đây là phân rã theo thứ tự quan sát, không phải cận nhân quả khi can thiệp.

|Điểm bị mất trên mẫu|Ext‑1|Ext‑2|
|---|---:|---:|
|j giống|0,655|1,367|
|j khác|23,106|19,181|
|Không có hit|0|4,643|

Nhóm cùng từ trội chỉ chiếm 2,76% [1,70, 4,17] / 5,43% [3,25, 7,82] tổng phần mất. Cặp kẹp cùng j theo khối lượng lớn nhất ở top 200 chỉ phủ 7,00% / 17,98% truy vấn. Loại theo tiêu chí đã định. Nếu xét mọi hạng, phần tích còn lại thắng ở 66,87% / 60,19% trên cặp kẹp cùng j. Chưa thể suy ra nên tăng trọng số phần này. Khác [P787](../P784/README.md) ở cách kẹp và phạm vi hạng. Tráo giữ chính xác j ở vị trí gốc, hoán vị các phần tử khác. Bootstrap theo cụm lớp 10.000 lượt seed 42.

Tính điểm 50,70 / 30,86 giây, hậu kiểm 22,47 / 16,67 giây. Sau P957 chạy transfer.py abd630 p959 launch, fetch.py p959 và report959.py. AP lệch P957 dưới 1,7e-7. [Thiết kế](plan.md) · [Bảng](effects959.csv).

## P960 · Hai phía có cùng ưu tiên từ của ảnh thắng?

[Thiết kế](plan960.md) · [Bảng](effects960.csv) · [Đối chứng P788](../P784/p788.md). Xét ảnh đúng giữa hai ảnh sai. Nếu từ trội của ảnh thắng là x, của ảnh thua là y, so xác suất x với y trong cùng sketch và trong ảnh thắng. Cặp trên và cặp dưới phải khác từ trội và lệch độ lớn biên log không quá 0,05. Chọn 4.096 cặp theo khối mất AP nghiêm ngặt của mỗi truy vấn có lỗi, lấy mẫu có hoàn lại seed 42. Chỉ phân tích sau chấm. CI theo lớp 10.000 lượt chưa gồm bất định do lấy mẫu cặp.

Độ phủ 94,93 / 72,91% tổng AP mất. Đồng thuận với ảnh thắng khi xếp sai 57,28 / 58,91%, khi xếp đúng 60,38 / 51,02%. Chênh −3,10 [−12,34, 6,27] / +7,89 [−1,73, 20,87] điểm phần trăm. Không qua tiêu chí +10 ở cả hai. Do x tối đa hóa tích, không thể có cả hai phía cùng đánh giá thấp x hơn y. Không được suy ra lỗi thuộc riêng photo từ một tỷ lệ cao của photo. Thời gian tính điểm 41,77 / 25,27 giây và hậu kiểm 7,82 / 3,86 giây. Tái lập qua transfer.py abd630 p960 launch, fetch.py p960 và report960.py.
