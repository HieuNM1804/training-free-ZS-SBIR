# P376 · Kiểm tra toàn tập trên cùng photo DD

Cố định CLIP ViT-B/32, một ảnh, 32.875 từ, beta 90, photo DD và dot. Các điểm dưới đây dùng đúng 14.179 / 12.694 sketch. Hai tập đều đang dùng phát triển. CI 95% bootstrap 10.000 lần ghép cụm lớp, seed 42.

|Cách đọc sketch|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD, query cố định, 49 patch|76,251190|74,526757|
|Query tự nhiên, 49 patch|76,442223|75,321896|
|CLS thông thường|74,367960|74,977734|
|Query cố định, giữ CLS|74,777871|73,638773|

Query tự nhiên 49 patch hơn DD +0,191 [−0,634, 1,067] / +0,795 [−0,673, 2,177]. Trúng top 32 ròng thêm 183 / 356 nhưng chỉ cứu 2/1.929 và 3/2.369 ca ngoài hạng 512. Đây là đối chứng kế thừa, chưa phải đóng góp mới. Chưa có bằng chứng riêng cho thay query. Chênh @200 trừ @all của hiệu ứng là +0,855 [0,459, 1,302] / +0,530 [0,063, 0,928].

Chạy start376.py full376a, measure.py và sensitivity.py với cache P308, P350. Xem checks.json. Khớp định danh và thứ tự. AP DD không trùng từng bit P249. Sai số tuyệt đối trung bình 0,000124 / 0,000204 điểm, tối đa 0,0101 / 0,1920. Đối chiếu trực tiếp P249 vẫn cho +0,19103 / +0,79511. Dùng nhánh DD chạy cùng phép chấm làm đối chứng chính. Không điều chỉnh tham số hay mở TU.
