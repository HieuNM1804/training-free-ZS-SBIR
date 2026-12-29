# P870 · Đổi thứ tự từ hay đổi dãy xác suất?

[Thiết kế](plan.md) · [Kết quả](effects.csv) · [Kiểm tra](manifest.json). Mẫu P867 gồm 1.000 và 840 sketch. Chỉ thay N50 → N49 trong block cuối. Tách thứ tự từ và dãy xác suất của mỗi ảnh. Đổi lần lượt hai yếu tố trên cả hai miền, lấy trung bình hai thứ tự can thiệp. Tương tác là hiệu ứng trên 32.875 trừ hiệu ứng trên 601. Hai bộ được đánh giá riêng. Bootstrap ghép lớp 10.000 lượt seed 42.

|Thành phần tương tác|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|Tổng|+2,584 [0,989, 4,365]|+4,114 [0,602, 7,997]|
|Thứ tự từ|+1,418 [−0,017, 3,287]|+1,026 [−0,673, 2,921]|
|Dãy xác suất|+1,165 [−0,023, 2,254]|+3,088 [0,350, 6,043]|
|Thứ tự trừ dãy xác suất|+0,253 [−1,805, 2,760]|−2,062 [−5,226, 0,895]|

Không đạt điều kiện ưu tiên sửa thứ tự từ. Chưa đủ bằng chứng rằng một yếu tố chi phối cả hai tập. Giữ nguyên dãy xác suất kiểm soát nhiều hơn giữ entropy. Sai khác mAP lớn nhất của bốn góc đối chứng với P867 dưới 0,00064 điểm, một truy vấn lệch 0,382 điểm AP. Sai số KD trên các hàng kiểm tra dưới 1,8×10⁻⁷ theo thang 0–1. Không công nhận như điểm của một phương pháp.
