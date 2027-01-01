# Nguồn tăng điểm khi truy hồi bằng CLIP ViT-B/32

Hai split Sketchy là tập phát triển đã được xem nhiều lần. Mỗi sketch được xử lý độc lập. Việc lập chỉ mục sử dụng toàn bộ gallery photo không nhãn và từ điển của chính CLIP. Nhãn chỉ dùng cho chấm điểm và phân tích sau xếp hạng. Không có mô hình phụ. So sánh với FP thuần thị giác cần ghi rõ khác biệt tài nguyên này.

| Cách chấm | Ext-1 mAP toàn bộ | P@100 | Ext-2 mAP@200 | P@200 |
|---|---:|---:|---:|---:|
| CLIP ảnh với ảnh | 30,16 | 41,41 | 36,18 | 33,66 |
| FP | 69,16 | 76,85 | 64,69 | 61,53 |
| Chọn patch 12/200/400 | 74,36 | 79,52 | 69,80 | 67,67 |
| P376 | 76,44 | 82,22 | 75,32 | 73,29 |
| CLIP gốc, bình phương phân bố từ từng photo | 74,38 | 79,98 | 74,00 | 72,49 |
| Sketch đọc 49 patch, từng photo | 75,97 | 80,59 | 74,73 | 73,14 |
| CLIP gốc, bình phương sau khi gộp theo lân cận | 82,75 | 82,35 | 76,97 | 76,05 |
| Sketch đọc 49 patch, photo gốc, gộp rồi bình phương | **84,05** | 83,58 | **77,65** | 76,90 |
| Sketch đọc 49 patch, photo dùng truy vấn cố định, gộp rồi bình phương | 84,57 | 83,97 | 77,59 | 76,78 |
| [Hai góc nhìn và diffusion ở nhánh cũ](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/gallery-diffusion-risk/docs/results/gallery-diffusion-risk/README.md) | 85,29 | 84,65 | 77,55 | 75,45 |

Dòng cuối lấy từ báo cáo trước, khác cách tạo biểu diễn. Không có so sánh ghép cặp với dòng này. Không ghép các giá trị tốt nhất từ hai cấu hình thành một phương pháp.

## Bản gọn không dùng FP

Trong block 12, giữ truy vấn CLS tự nhiên của sketch, chỉ cho nó đọc 49 key/value patch. Giữ residual CLS, bias, MLP, LayerNorm và phép chiếu cuối. Photo dùng CLIP gốc. Không chọn một patch riêng. Các đầu ra trong `ce_readouts.encode` lần lượt là FP, Q, B, CLIP gốc. Q và B đều giữ residual. Chỉ B dùng truy vấn cố định từ CLS khởi tạo. Các vector FP tính kèm dùng cho đối chứng.

Cùng một bộ 32.875 token lấy từ CLIP được mã hoá một lần bằng text encoder. Với mỗi vector đơn vị $x$, tính $p(x)=\mathrm{softmax}(90xT^\top)$. Tìm 200 ảnh gần từng photo theo cosine ảnh gốc, loại chính nó. Tính $m_i$ là trung bình các phân bố từ trong nhóm ấy. Truy hồi theo $p(Q)\cdot (m_i^2 / \sum_w m_{iw}^2)$. Bình phương từng phần tử. Có thể lập chỉ mục trước. Chi phí bộ nhớ cho bảng dense float32 Ext-1 khoảng 2,1 GiB. Xếp hạng trên toàn gallery. Không cần sketch thứ hai.

## Hiệu ứng tách riêng

[Ext-1](patchstudy/ce_isolate_1.json) và [Ext-2](patchstudy/ce_isolate_2.json) cho phép thay đúng một biến. Với Q, lân cận tăng 8,08 và 2,92 điểm. Với lân cận, Q tăng 1,30 và 0,69. Tương tác hai yếu tố là −0,29 và −0,04. Khoảng 95% theo lớp cho tương tác đều chứa 0. Chưa thấy cơ sở để nói gallery khai thác riêng lợi ích của patch. Với cùng cách đọc Q, nếu dùng trung bình thuần sẽ được 82,94 và 76,00. Khoảng 95% cho phần tăng do bình phương là [−0,07, 2,31] và [−1,49, 4,51].

[Đối chứng Ext-1](patchstudy/ce_plaincheck_1.json) và [Ext-2](patchstudy/ce_plaincheck_2.json) dùng 10.000 lần bootstrap theo lớp, ghép cặp theo sketch, seed 42. KD-SBIR nhận điểm thứ tự duy nhất sau stable sort để tránh làm tròn các xác suất rất nhỏ. Lệch tối đa 0,000031 điểm với cách tính vector hóa cùng lô 128. Đã chấm 14.179 sketch với 17.100 ảnh và 12.694 sketch với 12.552 ảnh. Trên nhóm có dưới 100 ảnh đúng trong 200 ảnh đầu của FP đã trừ trung tâm, bản gọn đạt 44,79 và 44,28. Chọn giữa bản gọn và bộ chọn patch cũ bằng AP thật chỉ cho biết trần 85,72 và 82,35. Không dùng trần này để suy luận.

## Các giả thuyết đã loại

- Hai từ khác nhau cùng ủng hộ cặp sketch và ảnh làm giảm kết quả sau mở rộng truy vấn (`ce_pairs`). Bỏ ảnh mạnh nhất trong 200 ảnh lân cận chỉ làm thay đổi +0,02 và +0,18 (`ce_support`).
- Đòi hai ảnh khác nhau xác nhận một từ đạt 84,51 và 77,61. So với bình phương rồi chuẩn hóa, chênh lệch −0,05 và +0,02 (`ce_agreement`). Nhân với phân bố chính photo cho 82,47 và 76,47 (`ce_cross`).
- Ép tổng xác suất mỗi từ trên toàn gallery về trước khi bình phương giúp nhiều với raccoon và rhinoceros, nhưng trung bình giảm xuống 82,02 và 76,62 (`ce_balance`). Chọn giữa patch và phương án dùng từ theo độ tập trung ảnh làm mất 2,46 và 1,53 (`ce_rescue`). Các thí nghiệm này dùng B cho photo.

- Dừng khi số cặp có cùng từ kỳ vọng đạt một dùng trung bình 25,80 và 24,96 ảnh. Điểm 82,40 và 77,64, so với 82,31 và 77,32 khi cố định 26 và 25 ảnh. Khoảng 95% của hai chênh lệch đều chứa 0. Chi phí tìm độ dài thích ứng có thể cao hơn dù số ảnh giữ lại ít hơn (`ce_stop`).

## Độ sâu của bảng xếp hạng

Giữ cùng 200 ảnh. Chiếu từng ảnh sang từ rồi lấy trung bình cho 84,05 / 77,65. Gộp vector trước khi chiếu cho 83,13 / 77,13. Chuẩn hóa vector trung bình rồi chiếu cho 83,20 / 76,91. Chỉ Ext-1 có chênh lệch rõ theo bootstrap lớp (`ce_order`).

Một đối chứng bỏ chọn hàng xóm bằng phép chiếu trực giao bảng xác suất từ lên không gian cột của đặc trưng gallery có hệ số chặn. Loại tự đóng góp theo công thức leave-one-out, giữ phần dương rồi bình phương và chuẩn hóa. Cách này vẫn dùng toàn gallery, tương đương hồi quy tuyến tính đóng trên dữ liệu không nhãn.

| Split và cách lập chỉ mục | mAP toàn bộ | mAP@200 | R@1000 | Hạng trung bình của ảnh đúng |
|---|---:|---:|---:|---:|
| Ext-1 · 200 ảnh gần | 84,05 | 83,98 | 85,02 | 848,24 |
| Ext-1 · Phép chiếu | 80,07 | 84,17 | 81,38 | 1074,84 |
| Ext-2 · 200 ảnh gần | 78,54 | 77,65 | 82,33 | 750,15 |
| Ext-2 · Phép chiếu | 73,98 | 77,76 | 78,20 | 906,32 |

Dù mAP@200 gần như ngang nhau, chênh lệch mAP toàn bộ là −3,98 và −4,56. Khoảng 95% tương ứng [−5,77, −2,43] và [−6,75, −2,65]. Hạng trung bình xấu đi ở toàn bộ 25 và 21 lớp. Xem [Ext-1](patchstudy/ce_depth_1.json) và [Ext-2](patchstudy/ce_depth_2.json). Các chỉ số bổ sung dùng để chẩn đoán, giữ nguyên chỉ số chính thức ở bảng đầu.

## Kiểm tra giả thuyết về từ chi phối

[Phân tích theo lớp, theo từ và trên hai nửa gallery](RANK_STUDY.md) bác bỏ giả thuyết dùng hạng của từ để quyết định xóa từ.

[Hoán đổi ảnh cùng lớp](NEIGHBOR_IDENTITY.md) là chẩn đoán bổ sung có nhãn, tách khỏi các phương pháp trong bảng.

[Thành phần từ vựng lặp lại](RESIDUAL.md) và [phân rã AP](AP_ACCOUNTING.md) giải thích giới hạn của phép hoán đổi có nhãn.

[Kiểm tra thông tin riêng của từng patch](PATCH_IDENTITY.md) tách trần chọn token khỏi hiệu ứng có nhiều ứng viên.

[Kiểm tra độ lệch điểm patch](PATCH_SKEW.md) cho thấy quy tắc chuyển từ QG sang FP làm giảm điểm trên cả hai split.

## Tái lập

Dùng Linux, CUDA, libseccomp2, Python 3.11 trở lên, PyTorch, TorchMetrics, NumPy, Pillow và tqdm. Đặt `FP_ROOT` trỏ tới Sketchy và `FP_CLIP` tới checkpoint OpenAI ViT-B/32 dạng JIT. Bắt đầu trong `patch-research` với đường dẫn tuyệt đối. Khởi chạy từ thư mục trống để tách cache và kết quả.

```bash
set -eu
export PYTHONPATH="$PWD/ab_src"
code="$PWD/patchstudy"
mkdir -p "$HOME/ce-replay"
cd "$HOME/ce-replay"
python -Bu "$code/gallery_fp.py" > gallery_fp.log
python -Bu "$code/ce_tokens.py" > ce_cache.log
for job in native language base diag align word pairs factor support read agreement decomp replay rescue classes lost balance cross minimal plaincheck isolate stop order projection depth dominant contest matched verify identity residual account moments constrained headroom skew rate
do
    python -Bu "$code/ce_${job}.py" > "ce_${job}.log"
done
```

`ce_*.json` lưu hàm băm của các tệp khi chạy. `_1.json` và `_2.json` lưu tổng hợp. Với kết quả dạng năm số, thứ tự là mAP, precision theo split, P@200, mAP nhóm khó, mAP nhóm còn lại. `ce_diag` chỉ đo độ chính xác trong 200 ảnh. Không đưa checkpoint, dữ liệu hoặc cache đặc trưng lên Git.
