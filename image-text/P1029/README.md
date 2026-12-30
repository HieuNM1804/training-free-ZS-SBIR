# P1029 · Hạng và xác suất tên cùng tăng vẫn có thể mất AP

Hậu kiểm DD sang P376 trên toàn hai tập. Đổi riêng xác suất tên đúng a, giữ phân bố có điều kiện còn lại r hoặc ngược lại theo P1028. Mỗi đại lượng mất chỉ tính phần âm, đặt phần tăng về 0 và chia cho toàn bộ số truy vấn của nhóm. Đây là kiểm tra có nhãn. Không đưa tên lớp vào suy luận.

Trong nhóm xác định trước khi xem AP, hạng và a cùng tăng trên 4.538 / 5.488 sketch. AP trung bình tăng 3,519 / 3,113. Tuy nhiên 637 / 898 sketch giảm ít nhất một điểm AP. Mức mất do chỉ đổi r trừ mức mất do chỉ đổi a là 1,211 [0,969, 1,470] / 1,968 [1,197, 2,998] điểm trên cả nhóm. Không suy ra giữ nguyên r sẽ tốt hơn vì phép tính này bỏ qua phần tăng.

Trên nhóm chọn sau khi thấy hạng tốt lên nhưng AP giảm ít nhất một điểm, a vẫn tăng ở 637/869 và 898/957 trường hợp. Chỉ số mass_up và AP_down1 tính theo %. Các chỉ số khác dùng điểm AP. CI 95% ghép lớp 10.000 lượt seed 42. [Đăng ký](plan.md) · [Số liệu](results.csv) · [Mã](report1029.py). Không chấm GPU thêm.

|Ext|Nhóm|Đại lượng|n|Giá trị [CI]|
|---|---|---|---:|---:|
|1|up_drop1|AP|869|-4.4136 [-5.1358, -3.7894]|
|1|up_drop1|name|869|0.8191 [0.4563, 1.2778]|
|1|up_drop1|other|869|-5.2328 [-6.1558, -4.3956]|
|1|up_drop1|mass_up|869|73.3026 [66.5624, 80.7018]|
|1|up_drop1|AP_down1|869|100.0000 [100.0000, 100.0000]|
|1|up_drop1|name_only_loss|869|0.1330 [0.0650, 0.2374]|
|1|up_drop1|other_only_loss|869|5.2424 [4.4044, 6.1762]|
|1|up_drop1|excess|869|5.1094 [4.2979, 6.0166]|
|1|up_drop1|net_gross_loss|869|4.4136 [3.7894, 5.1358]|
|1|up_mass|AP|4538|3.5193 [2.1556, 4.7951]|
|1|up_mass|name|4538|2.7330 [1.5530, 3.8067]|
|1|up_mass|other|4538|0.7863 [0.0078, 1.5734]|
|1|up_mass|mass_up|4538|100.0000 [100.0000, 100.0000]|
|1|up_mass|AP_down1|4538|14.0370 [10.7713, 18.3361]|
|1|up_mass|name_only_loss|4538|0.0000 [0.0000, 0.0001]|
|1|up_mass|other_only_loss|4538|1.2113 [0.9691, 1.4704]|
|1|up_mass|excess|4538|1.2113 [0.9691, 1.4704]|
|1|up_mass|net_gross_loss|4538|0.7041 [0.5180, 0.9247]|
|2|up_drop1|AP|957|-9.8610 [-11.5940, -7.7763]|
|2|up_drop1|name|957|0.8630 [0.4723, 1.5004]|
|2|up_drop1|other|957|-10.7240 [-12.6651, -8.4018]|
|2|up_drop1|mass_up|957|93.8349 [89.7297, 95.9890]|
|2|up_drop1|AP_down1|957|100.0000 [100.0000, 100.0000]|
|2|up_drop1|name_only_loss|957|0.1909 [0.0727, 0.4222]|
|2|up_drop1|other_only_loss|957|10.8774 [8.5377, 12.8353]|
|2|up_drop1|excess|957|10.6865 [8.3144, 12.6780]|
|2|up_drop1|net_gross_loss|957|9.8610 [7.7763, 11.5940]|
|2|up_mass|AP|5488|3.1133 [0.9009, 5.4582]|
|2|up_mass|name|5488|2.0187 [0.9988, 3.3580]|
|2|up_mass|other|5488|1.0946 [-0.5444, 2.7404]|
|2|up_mass|mass_up|5488|100.0000 [100.0000, 100.0000]|
|2|up_mass|AP_down1|5488|16.3630 [9.9485, 24.2207]|
|2|up_mass|name_only_loss|5488|0.0707 [0.0156, 0.1549]|
|2|up_mass|other_only_loss|5488|2.0387 [1.2832, 3.0569]|
|2|up_mass|excess|5488|1.9680 [1.1974, 2.9984]|
|2|up_mass|net_gross_loss|5488|1.6757 [0.9440, 2.6563]|
