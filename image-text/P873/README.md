# P873 · Bù theo phần chung giữa CLS và patch trong không gian từ

[Thiết kế](plan.md) · [Mã](p873.py) · [Kết quả](effects.csv) · [Xác minh](manifest.json). Loại. Mẫu 1.000 / 840 sketch, toàn gallery, đóng băng photo DD, drawing cả hai phía. Một ảnh, không tham chiếu. Bootstrap lớp 10.000 seed 42.

|Can thiệp|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|P376|76,238|74,810|
|Bỏ gC, chưa bù|75,743|76,037|
|Bù theo Gram text|75,784|76,207|
|Xoay hệ số một head|75,696|75,809|
|Cùng hệ số trung bình|75,811|76,021|
|Đổi sang Euclid|75,784|76,200|

So P376 −0,454 [−1,355, 0,413] / +1,398 [−0,413, 3,524]. Hệ số bằng 0 ở 91,59% / 91,29% cặp head và sketch. Trung bình 0,027 / 0,030. Giả thuyết CLS xác nhận nội dung patch chưa giải thích được dữ liệu. Kiểm tra công thức Gram khớp chiếu trực tiếp trong 3×10⁻⁸ trên hai sketch mỗi split. Các đối chứng gốc lệch dưới 0,00005 mAP.
