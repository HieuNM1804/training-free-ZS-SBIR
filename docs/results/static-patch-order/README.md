# Thứ tự patch hay mức tập trung của attention?

[Đầu đọc đã khóa](../static-patch-read/README.md) thay cả query và việc có xét key CLS hay không. Ở đây giữ softmax trên đúng 49 patch ở cả hai đầu. Thay query gốc bằng query tạo từ CLS trước block 1, trong khi giữ nguyên từng key, value và các nhánh khác.

## Đổi thứ tự và đổi dãy trọng số

Với từng ảnh và từng head, sắp 49 logit từ thấp đến cao. Dùng đúng dãy cũ nhưng gán theo thứ tự vị trí mới để giữ nguyên tập xác suất và entropy. Phép ngược lại giữ thứ tự cũ nhưng đổi dãy. Ở một cặp đối chứng khác, tách logit đã trừ trung bình thành vector đơn vị và độ dài. Đổi riêng độ dài tương ứng với điều chỉnh nhiệt độ theo ảnh và head. Mỗi điều kiện dùng cùng quy tắc chuẩn hóa theo mốc. Chia đều phần tương tác bằng cách lấy trung bình hai thứ tự thay đổi.

| Phần đóng góp | mAP ảnh–ảnh Ext-1 / Ext-2 | mAP kết hợp Ext-1 / Ext-2 |
|---|---:|---:|
| Đổi thứ tự vị trí | +1,744 / +0,765 | +0,216 / +0,217 |
| Đổi dãy đã sắp | +1,140 / +1,610 | +0,246 / +0,153 |
| Đổi hướng logit | +2,403 / +1,273 | +0,294 / +0,280 |
| Đổi độ dài logit | +0,481 / +1,102 | +0,168 / +0,090 |
| Tổng mỗi cặp | +2,884 / +2,375 | +0,462 / +0,370 |

Tương quan thứ hạng trung bình giữa hai cách là 0,913 / 0,912 ở sketch và 0,799 / 0,791 ở photo. Tuy vậy patch đứng đầu trùng nhau chỉ 49,15% / 48,82% ở sketch và 45,20% / 45,07% ở photo. Có nhiều thay đổi ở đỉnh dù phần lớn trật tự chung vẫn còn.

Với mAP ảnh–ảnh trên Ext-1, hai khoảng 95% cho thứ tự và dãy trọng số lần lượt là [0,436, 3,033] và [0,517, 1,783]. Trên Ext-2 là [−0,246, 1,833] và [−0,213, 3,916]. Kết quả chưa cho phép kết luận phần đổi thứ tự luôn chiếm ưu thế. Phân rã theo hướng và độ dài cũng không trùng với phân rã theo thứ tự và dãy. Đổi hướng có thể thay cả dãy xác suất dù giữ nguyên độ lệch chuẩn logit.

## Đổi phía sketch, phía photo và cách tính mốc

Đo đủ 8 tổ hợp. Mỗi tổ hợp tính một tâm và ma trận chung cho hai miền từ cùng 4.096 photo seen. Trạng thái mốc quyết định dùng query gốc hay query cố định để mã hóa các ảnh seen. Dùng trung bình trên 6 thứ tự thay ba thành phần. Bảng là đóng góp có dấu vào cùng tổng ở trên.

| Đổi đầu đọc ở | mAP ảnh–ảnh Ext-1 / Ext-2 | Kết hợp Ext-1 / Ext-2 |
|---|---:|---:|
| Sketch | +1,614 / +2,197 | +0,203 / +0,282 |
| Photo | +2,360 / +0,937 | +0,309 / +0,110 |
| Photo mốc | −1,091 / −0,759 | −0,049 / −0,022 |

Đổi cả hai phía đều có ích theo ước lượng điểm. Tính lại hệ quy chiếu theo đầu đọc mới làm giảm một phần lợi ích so với dùng hệ quy chiếu của đầu đọc cũ. Đó là đối chứng giữa **hai** hệ được dựng từ mốc. Không thể suy ra tác dụng của việc bỏ hoàn toàn dữ liệu mốc. Không dùng hàng nào để chọn lại phương pháp.

[Mã hoán đổi](../../../tf_sbir/static_patch_order.py) · [Chấm](../../../experiments/static_patch_order/study.py) · [Ext-1](results/order-sketchy_1.json) · [Ext-2](results/order-sketchy_2.json). Pilot 800 / 672 sketch cùng toàn bộ 17.100 / 12.552 photo, giữ nguyên bản trùng. CLIP ViT-B/32 đóng băng, hai T4 Kaggle, seed 42. mAP@all / mAP@200, khoảng 95% lấy mẫu lại theo lớp 5.000 lần, chưa điều chỉnh nhiều phép thử.

```powershell
python -m experiments.static_patch_order.verify
python -m pytest tests/test_static_patch_order.py -q
```
