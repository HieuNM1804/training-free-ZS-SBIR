# P1022 · Tách ảnh hưởng của vị trí khỏi phép chia xen kẽ

Mỗi nhóm giữ một nửa số vị trí trong từng vòng vuông quanh tâm. Tâm nằm ở nhóm 25 token. Hoán đổi hai nhóm ngoài tâm ở mỗi lần đo để mỗi vị trí ngoài tâm xuất hiện như nhau ở cả hai nhóm. Đọc riêng từng nhóm từ block đầu như P1018. So sánh AP trung bình của bốn phép chia ngẫu nhiên cố định với AP trung bình khi chia xen kẽ. Không gộp thứ hạng. Mẫu P930 gồm 1.000 và 840 sketch, đủ gallery.

|Tập|Kích thước|Xen kẽ|Ngẫu nhiên|Chênh và CI 95%|Chênh nhỏ nhất qua 4 lần|
|---|---|---:|---:|---:|---:|
|Ext-1 @all|25|43.620|46.949|+3.329 [1.546, 5.166]|+3.003|
|Ext-1 @all|24|36.400|40.016|+3.616 [1.938, 5.357]|+3.005|
|Ext-1 @all|avg|40.010|43.483|+3.473 [1.768, 5.209]|+3.059|
|Ext-2 @200|25|47.031|48.242|+1.211 [-1.025, 3.651]|+0.427|
|Ext-2 @200|24|39.614|41.583|+1.969 [-0.320, 4.272]|+0.279|
|Ext-2 @200|avg|43.323|44.913|+1.590 [-0.586, 3.833]|+0.353|

Dừng theo [tiêu chí](plan.md). Dấu dương ở cả bốn phép chia nhưng CI Ext-2 chứa 0 cho cả hai kích thước. Cân bằng vị trí ngoài tâm giúp giải thích vì sao hiệu ứng không còn chỉ tập trung vào một phía như P1021. Không tách được riêng tác động của sự liền kề. Đây là chẩn đoán về các nhánh tách rời, không phải mức tăng so với P376.

Mỗi nhánh dùng RGB của cùng một sketch. Mọi kết quả gốc chung khớp P1018, sai số AP so P931b dưới 2,4e−7. Bootstrap ghép lớp 10.000 seed 42. T4 mất 357,15 / 274,59 giây. Chạy p1022.py sau P931b và report1022.py sau P1018b. [Bảng đầy đủ](effects1022.csv).
