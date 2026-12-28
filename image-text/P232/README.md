# P232 · Tăng AP dù biên trung bình đã dương

Hậu kiểm Sketchy Ext-1 trên đủ 14.179 sketch, 17.100 photo, không dùng nhãn ở bước suy luận. d là chênh điểm trung bình đúng trừ sai, i là điểm ảnh nguồn trừ trung bình các ảnh còn lại cùng lớp. r là chuẩn L2 của hai biên. Một thang dương và hằng số chung trên hàng giữ nguyên hướng. Thống kê này chỉ dùng sau chấm.

|Can thiệp|Δ mAP|Δ d/r [CI95]|Δ i/r|d âm → dương|d dương → âm|% tổng tăng AP dương từ nhóm âm → dương|
|---|---:|---:|---:|---:|---:|---:|
|Best202-SketchOn|+5.484|-0.0237 [-0.0403, -0.0065]|-0.0009|135|170|1.50|
|DD01-DD11|+9.112|+0.0166 [-0.0224, 0.0591]|+0.0185|362|179|3.95|
|DP01-DP11|+7.997|+0.0082 [-0.0231, 0.0447]|+0.0214|302|136|2.86|
|NativeQOff-CLIP|+8.759|+0.0563 [0.0182, 0.1013]|-0.0035|369|67|0.98|
|PD01-PD11|+10.264|+0.0279 [-0.0116, 0.0705]|+0.0244|362|153|2.17|
|PL-BothL|+7.997|+0.0082 [-0.0231, 0.0447]|+0.0214|302|136|2.86|
|PP01-PP11|+9.874|+0.0190 [-0.0143, 0.0554]|+0.0265|300|130|1.82|
|ProfileP-Best202|+1.002|-0.0154 [-0.0327, 0.0015]|-0.0231|82|146|1.56|
|TextQOff-TextNative|+5.939|+0.0224 [-0.0242, 0.0772]|-0.1373|308|354|1.47|

H1 trượt. Route giảm d/r ở 20 lớp. H2 đạt. ProfileP giảm i/r ở 17 lớp, trung bình −0,0231 [−0,0419, −0,0043]. H3 trượt. Route tắt β sketch chỉ có 135/14.179 truy vấn chuyển d âm sang dương, chiếm 1,50% [0,12%, 4,52%] của tổng mức tăng dương. Tỷ lệ này không phải phần trăm của mức tăng ròng. Không suy ra ảnh nguồn được phân biệt tốt từ d/r. Dịch riêng từng photo có thể thay các biên.

Dung sai 1e−5, bootstrap ghép lớp 10.000 lượt seed 42. Xem [khóa](plan.md) và [bảng chi tiết có kết quả ở 1e−4](decision.json). Tái lập bằng check.py từ thư mục chứa ket-qua.
