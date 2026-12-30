# P956b · Chỉ di chuyển ảnh nguồn có thể tăng AP đến đâu?

Trên mẫu 40 sketch mỗi lớp P930, phần lớn lợi ích của việc nhận ra ảnh nguồn ở Ext‑2 đến từ các truy vấn có rất ít ảnh đúng. Không thể giải thích một bước tăng lớn ở Ext‑1 bằng riêng liên kết với ảnh nguồn. Chỉ thay vị trí của đúng một ảnh trong hậu kiểm. Mọi ảnh khác, kể cả bản trùng, giữ thứ tự. Đây là oracle dùng nhãn, tuyệt đối không áp dụng lúc truy hồi.

|Mẫu|Gốc|Đưa nguồn lên đầu|Δ [CI95 ghép lớp]|
|---|---:|---:|---:|
|Ext‑1 P376|76,2383|76,2909|0,0526 [0,0431, 0,0627]|
|Ext‑1 DD|76,4229|76,4752|0,0523 [0,0422, 0,0630]|
|Ext‑2 P376|74,8097|81,7098|6,9001 [5,0100, 9,2274]|
|Ext‑2 DD|74,5080|81,8346|7,3265 [5,4150, 9,5138]|

Đưa nguồn lên hạng 1 đạt tối đa với mọi thứ tự cố định của phần còn lại. Khi nguồn ở trong cutoff, đổi chỗ lên trên với ảnh sai giúp precision tại vị trí ảnh đúng, đổi chỗ với ảnh đúng giữ nguyên chuỗi nhãn. Khi đưa từ ngoài vào, precision ở mỗi ảnh đúng còn lại không giảm vì (h+1)/(r+1) ≥ h/r. Phần tử mới có precision 1, dù thay một hit ở cuối hay thêm một hit. Ở Ext‑2, nếu trước đó không có hit nào thì AP từ 0 lên 1 do mẫu số KD bằng số hit trong top 200. Riêng 39/840 truy vấn P376 như vậy đóng góp 4,6429 điểm. Nhóm 1–9 hit thêm 1,6588 điểm. Không ngoại suy sang việc thay vị trí nhiều ảnh.

P956 bị lệch tie do lấy 201 thay vì 200. P956b chốt đúng thứ tự 200 và khớp 100% AP với P931b. Thời gian tính điểm 14,90 / 9,28 giây. Seed 42, 10.000 lượt bootstrap. Sau P946, chạy transfer.py abd630 p956b launch, fetch.py p956b và report956b.py. [Kế hoạch](plan.md) · [Sửa tie](plan956b.md) · [Bảng](effects956b.csv).

## P957 · Chấm chéo trên cùng thứ tự và cùng sketch

Chỉ di chuyển ảnh nguồn lên đầu. Với P376, mức tăng @all ở hai tập là +0,0526 / +0,0972. KD @200 là +9,5141 / +6,9001. Chia cùng tử số @200 cho hằng 200 chỉ còn +0,1450 / +0,2525. Chênh KD @200 trừ @all đạt +9,46 [6,61, 12,63] / +6,80 [4,92, 9,12] điểm. DD tái hiện cùng hướng. Kết quả do cách tính và số hit chứ không riêng Ext‑2. Không thay evaluator. Chạy p957 sau p956b và report957.py. Sai số điểm KD khi đối chiếu tối đa 1,79e−7, cùng checksum ma trận điểm. [Đăng ký](plan957.md) · [Bảng](effects957.csv).

## P958 · Số ảnh tối thiểu trong hai kiểu can thiệp giới hạn

Kế thừa [P195](../P195/README.md). Trên mẫu P376 Ext‑1, cho phép di chuyển nhiều nhất m ảnh đúng mỗi truy vấn lên đầu. Trần tăng ở m = 37 là 3,9854 và ở m = 38 là 4,0681 [3,4941, 4,6311] điểm @all. Nếu chỉ được dời ảnh sai xuống cuối, số tương ứng để trần đạt +4 là 193. Với DD lần lượt là 39 và 204. Đây là giới hạn của hai kiểu thay thứ hạng riêng lẻ, không áp dụng nếu thay đồng thời hai phía. Đo thêm Ext‑2 @all để đối chiếu, không dùng thay @200.

Gọi rⱼ là hạng của hit thứ j, n là tổng số hit. Trường hợp tối ưu đưa m hit cuối lên đầu, giữ thứ tự phần khác. Lấy tổng m + Σ(j+m)/(rⱼ+m) với j từ 1 đến n−m rồi chia n khi m≤n. Đổi bất kỳ hit đã chọn nào sang một hit muộn hơn chỉ có thể giúp các hit còn lại. Nếu dời m ảnh sai đầu tiên xuống cuối thì hạng mới của hit j là max(j,rⱼ−m). Giữ mọi ảnh. Đã kiểm tra m=5 bằng thứ tự tường minh, kiểm tra AP ban đầu từng truy vấn, bootstrap lớp 10.000 lần seed 42. Sau p957 chạy p958 và report958.py. Tính điểm 14,90 / 9,27 giây. [Thiết kế](plan958.md) · [Bảng](effects958.csv).
