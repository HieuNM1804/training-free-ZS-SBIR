# Key và Value từ CLS giúp truy hồi ở đâu?

[Thiết kế trước khi chạy](CONDITIONAL_PROTOCOL.md) · [Mã can thiệp](patchstudy/cond_encode.py) · [Mã chấm](patchstudy/cond_grade.py)

**Dừng cách chọn bằng độ nhạy của patch với CLS.** Cả Key và Value có ích khi giữ nguyên vị trí nhận. Mức thay đổi vector khi thay từng đầu vào không dự báo ổn định vị trí nào có AP cao hơn trong một cặp đã ghép.

## Kết quả trên các patch có nét

Mỗi sketch có cùng trọng số. Hai chữ số biểu thị Key và Value từ sketch gốc (1) hoặc từ ảnh trắng (0). Chỉ thay CLS trên dòng nhận, 48 nguồn khác từ sketch. Giữ tự chú ý tại vị trí nhận. Đơn vị là điểm AP. Chênh lệch tính trước khi làm tròn.

| Sketchy | 00 | 10 | 01 | 11 | Hiệu Key, 11 − 01 | Hiệu Value, 11 − 10 | Tương tác |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ext-1 | 37,85 | 40,25 | 41,03 | 43,80 | +2,76 [2,17, 3,38] | +3,55 [2,24, 4,83] | +0,37 [0,15, 0,60] |
| Ext-2 | 39,63 | 42,28 | 41,64 | 44,72 | +3,08 [2,25, 3,97] | +2,44 [0,80, 4,07] | +0,43 [0,21, 0,65] |

Hiệu Key trừ hiệu Value là −0,79 [−2,14, 0,66] và +0,64 [−1,16, 2,59]. Chưa thể xác định đường nào quan trọng hơn. Lợi ích trên đây vốn có trong CLIP. Ở vị trí được bộ chọn gallery cũ chọn, điều kiện 11 tái lập 74,358 và 69,795. AP 11 dùng vector gốc lưu từ lượt chạy FP.

## Có thể chọn bằng độ nhạy?

Trong 12 patch gần FP nhất, so cặp kề nhau trong thứ tự cosine, giữ các cặp cùng loại ô và cách nhau tối đa 0,01 cosine. Cân hai hướng ưu tiên gần và xa FP, cho nửa điểm khi hòa. Khoảng 95% bootstrap theo lớp, 10.000 lần, seed 42.

| Split | Số cặp | Key chọn đúng (%) | Value chọn đúng (%) |
|---|---:|---:|---:|
| Ext-1 | 48.268 | 49,61 [48,42, 50,75] | 50,02 [48,87, 51,19] |
| Ext-2 | 44.771 | 50,73 [49,46, 51,91] | 49,87 [48,52, 51,27] |

Kết quả khi bỏ ngưỡng 0,01 vẫn có bốn khoảng chứa 50%. Có thể một patch thay đổi mạnh theo hướng không liên quan đến đối tượng. Phép đo này chỉ kiểm tra độ lớn thay đổi. Hai split được dùng để phát triển, chưa dùng TU-Berlin.

## Tái lập

Nhánh research/sketch-patch-conditional. Giao thức 8405c77b, mã hóa 5a389d9c, chấm 2f6d6d46. Notebook training-free.ipynb, Colab NVIDIA A100-SXM4-40GB, 12 CPU. Khôi phục ảnh từ [Sketchy](https://www.kaggle.com/datasets/b20dccn616nguynhutun/sketchy). Dùng biến môi trường và các thư viện như [hướng dẫn](CORETRIEVAL_REPLAY.md), với thư mục làm việc trống và code trỏ đến thư mục patchstudy.

~~~bash
set -eu
for job in gallery_fp ce_tokens ce_native cond_encode cond_grade
do
    python -Bu "$code/$job.py" > "$job.log" 2>&1
done
~~~

Có thể chồng tác vụ sau khi có đầu vào. Phiên đo chạy CUDA Graph cho từng sketch với 5 worker đọc sketch và 6 worker đọc photo. Lưu ba tổ hợp can thiệp trên ổ tạm Colab. So 72 ca với MultiheadAttention, sai số lớn nhất dưới 0,0000015. So 11 với lượt gốc trên 26.873 sketch, sai số lớn nhất dưới 0,000029. Ảnh trắng có thể đưa mô hình ra ngoài phân bố. Biên trong JSON bằng 100 lần hiệu cosine trung bình của ảnh cùng và khác lớp. Nhãn chỉ chấm và chia nhóm hậu kiểm.

[Mã hóa Ext-1](patchstudy/cond_encode_1.json) · [Mã hóa Ext-2](patchstudy/cond_encode_2.json) · [Chấm Ext-1](patchstudy/cond_grade_1.json) · [Chấm Ext-2](patchstudy/cond_grade_2.json)
