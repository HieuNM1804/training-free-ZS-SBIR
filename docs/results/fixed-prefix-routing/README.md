# Bốn câu mô tả và hai phép đánh giá riêng

**Đính chính.** Khi tái tạo bảng văn bản từ CLIP, tôi phát hiện mô tả trước đây về hai prompt của B1 không khớp với các vector đã sử dụng. Cả 601 tên đều khớp với một câu cho mỗi miền. Sau khi dựng lại đúng các biến đổi của B1, tôi chạy lại từ ảnh gốc với cặp câu đã quy định. Không thay k, β, ảnh mốc, trọng số, từ điển hoặc bộ chấm.

| Tên trong báo cáo | Sketch | Photo |
|---|---|---|
| Bảng cũ trong `baselines/text601_k8_sum` | `a sketch of a {t}.` | `a photo of a {t}.` |
| Cặp quy định | `a drawing of a {t}.` | `a photo of the {t}.` |

Nhãn `draw`, `drawing` và `D` trong các lượt dùng bảng cũ chỉ nhánh sketch. Tên biến từng khiến tôi gán nhầm câu trong tài liệu. Ghi chú `public_vocabulary` trong [bản khóa cũ](../visual-patch-nullspace/decision.json) cũng mô tả sai bảng đó. Giữ nguyên tệp khóa, điểm đã công bố và mã băm lịch sử. Bản đính chính này chỉ áp dụng cho các thí nghiệm nạp đúng bảng có mã băm ở dưới. Cấu hình có nhiều câu mô tả trong các nghiên cứu khác có nguồn riêng.

[Đánh giá độ mới, đối chứng mạnh và khoảng tin cậy đồng thời](contrasts.md)

## Kiểm tra từ nguồn tới vector

- [Từ điển](../../../baselines/text601_k8_sum/words.json) gồm 601 tên Open Images boxable, SHA-256 bắt đầu bằng `040a40ea2822`. Không chọn từ theo nhãn test.
- Xác nhận tệp checkpoint OpenAI ViT-B/32 `40d365715913` và toàn bộ tham số sau khi nạp `0a3e740da052`. Một lần kiểm tra ban đầu nhầm hai loại mã băm và dừng trước suy luận. Mã mới kiểm tra riêng từng loại.
- [Chuỗi token của cặp quy định](../../../experiments/fixed_prefix_routing/tokens.json) được tái tạo từ BPE có SHA-256 bắt đầu `924691ac288e`. So độc lập với OpenCLIP SimpleTokenizer, cả 2.404 câu thuộc hai cặp khớp từng token gồm cả phần đệm. Có 14 tên mà dấu chấm cuối đi chung với ký tự trước. Không suy luận vị trí tên bằng cách cắt cứng hai token cuối.
- Lượt khôi phục đầu tiên cho sai số L2 tối đa với CLIP gốc chỉ 0,00000169 nhưng thất bại khi so với [bảng lưu](../../../baselines/text601_k8_sum/raw-text-bank.pt) có SHA-256 bắt đầu `c7ef4b484b47`. Kiểm tra riêng các khả năng về dấu câu, mạo từ và mẫu câu từng xuất hiện trong mã. Không đọc ảnh khi truy nguồn. Không đưa tổ hợp nhiều câu trong phép đối chiếu này vào truy hồi.

| So với bảng cũ, 601 tên mỗi miền | Cosine trung bình | Cosine nhỏ nhất | L2 lớn nhất | Số hàng L2 dưới 0,0001 |
|---|---:|---:|---:|---:|
| Sketch, câu khôi phục | 1,000000 | 0,99999988 | 1,26 × 10⁻⁷ | 601 |
| Photo, câu khôi phục | 1,000000 | 0,99999988 | 2,09 × 10⁻⁷ | 601 |
| Sketch, câu quy định | 0,979873 | 0,969544 | 0,246802 | 0 |
| Photo, câu quy định | 0,970587 | 0,867747 | 0,514302 | 0 |

Các hàng vẫn nhận đúng tên của mình là hàng gần nhất trong cả hai trường hợp. Đối chiếu ID hoặc kiểm tra tên gần nhất đều bỏ sót sai khác. [Kết quả truy nguồn](results/forensic.json) · [Mã kiểm tra](../../../experiments/fixed_prefix_routing/forensics.py)

## Dựng lại B1 công bằng

Từ bảng cũ dựng lại bốn hướng chênh lệch miền, một hướng chung phía sketch, hai hướng chung phía photo và phổ có điều chuẩn ở cả hai miền. So các toán tử, ma trận Gram và vector đầu ra thay vì so trực tiếp dấu của vector riêng. Sai số tuyệt đối lớn nhất 6,60 × 10⁻¹². Sai số vector B1 trên từng truy vấn dưới 0,00000001. Cả AP và P của B1 cũ khớp từng truy vấn với [lượt chấm nghiêm ngặt](../local-lexical-agreement/README.md).

Dùng chính hàm đó với bảng danh từ mới, kể cả hướng và phổ. [Hàm truy vấn lịch sử](../beta30-text-baseline-v1/reference_query.py) dùng k=601, β=30. Ở hai phương pháp, thay mọi nơi dùng văn bản gồm prior β=10, vector truy vấn β=30, hướng từ khi bỏ phiếu theo patch, xác suất từ trên photo và các mặt phẳng điều kiện. Đường thị giác, 4.096 photo seen không nhãn và hệ số hiệp phương sai giữ nguyên. Phiên bản dùng bộ lọc cố định là WG. Phiên bản chính thêm [bằng chứng từ những tên còn lại](../conditional-name-residual/README.md). Mỗi ảnh có một lần đọc từ pixel chuẩn. Thử tái hiện ảnh đầu tiên riêng lẻ và trong lô khác chỉ để kiểm tra độc lập theo ảnh.

[Hình học văn bản](../../../tf_sbir/explicit_prompt_geometry.py) · [Mã chấm](../../../experiments/fixed_prefix_routing/replay.py) · [Khóa trước TU](results/prompt-lock.json) · [Phân tích đường truyền từ tiền tố](paths.md)

## Kết quả đầy đủ

Đơn vị là điểm phần trăm. Mỗi ô gồm mAP / precision. Ext-1 dùng tất cả ảnh và P@100, Ext-2 dùng mAP@200 và P@200, TU dùng tất cả ảnh và P@100. Trung bình ba giao thức lấy trọng số bằng nhau trước làm tròn.

| Câu mô tả | Điểm truy hồi | Ext-1 | Ext-2 | TU-Berlin | mAP TB |
|---|---|---:|---:|---:|---:|
| Bảng cũ | B1 mạnh | 68,460 / 73,863 | 69,887 / 67,546 | 69,852 / 75,107 | 69,400 |
| Bảng cũ | WG | 76,964 / 80,512 | 75,498 / 73,694 | 75,216 / 78,892 | 75,893 |
| Bảng cũ | WG với phần dư theo tên | 76,999 / 80,598 | 75,575 / 73,790 | 75,278 / 78,947 | 75,950 |
| Cặp quy định | B1 mạnh | 68,803 / 73,711 | 69,727 / 67,374 | 69,996 / 75,195 | 69,509 |
| Cặp quy định | WG | 77,006 / 80,928 | 75,660 / 74,106 | 74,800 / 78,046 | 75,822 |
| Cặp quy định | WG với phần dư theo tên | **77,040 / 81,010** | **75,735 / 74,208** | **74,836 / 78,069** | **75,870** |

**Đạt ngưỡng tổng thể.** Phương pháp đầy đủ hơn B1 dùng cùng cặp quy định +8,237 [5,593, 11,040] / +6,008 [2,312, 9,563] / +4,840 [2,319, 7,603] điểm mAP, tăng ở 24/25, 18/21 và 25/30 lớp. Trung bình tăng 6,362 [4,374, 8,377] điểm. Nếu so với B1 cũ trên cả ba bộ, tăng 6,471 [4,450, 8,529]. B1 cũ mạnh hơn trên Ext-2 và kém hơn trên hai bộ còn lại.

**Chưa đạt 75 ở từng bộ với cặp quy định.** TU thấp hơn 75 khoảng 0,164 điểm. Không chọn lại theo TU. Tác động của việc thay prompt lên hệ đầy đủ là +0,041 / +0,160 / −0,441 điểm, trung bình −0,080 [−0,647, 0,513]. Chưa thể kết luận một cặp câu tốt hơn.

**Chưa tách được đóng góp lớn của phần mới nhất.** Khi cùng dùng cặp quy định, thêm phần dư theo tên lên WG chỉ tăng 0,034 / 0,075 / 0,036 điểm. Trung bình +0,048 [−0,029, 0,136]. Do đó không thể quy mức tăng 6,362 cho phép chiếu phần dư. Đổi câu vẫn có tác động đáng chú ý lên thứ hạng từng ảnh. Trong top 10 toàn gallery, phương pháp đầy đủ trúng 504 / 507 ảnh nguồn thay cho 443 / 505 trước đó. Dùng WG với cặp quy định trúng 472 / 489 lượt.

| Bản dùng cặp quy định | Ext-1 | Ext-2 | TU-Berlin |
|---|---:|---:|---:|
| B1 trượt hoàn toàn | 1.183 | 688 | 100 |
| WG trượt hoàn toàn | 1.183 | 736 | 133 |
| Phương pháp đầy đủ trượt hoàn toàn | 1.152 | 726 | 130 |
| Phương pháp đầy đủ cứu được so với B1 | 373 | 275 | 34 |
| Phương pháp đầy đủ làm trượt thêm so với B1 | 342 | 313 | 64 |

Trượt hoàn toàn nghĩa là cửa sổ precision không có ảnh nào đúng lớp. Riêng TU, có 30 lượt trượt ròng tăng thêm dù mAP tăng. Trong so sánh với WG, phần dư theo tên giảm 31 / 10 / 3 lượt trượt. Chỉ báo cáo tỷ lệ tìm lại ảnh mẫu trên Sketchy vì TU không có liên kết nguồn tương ứng.

## Phạm vi và tái lập

Cùng gallery 17.100 / 12.552 / 27.262 ảnh, toàn bộ 14.179 / 12.694 / 2.130 truy vấn. Giữ 12 / 47 / 400 dòng trùng byte sau lần đầu, mọi ảnh mốc và một trường hợp trùng byte giữa mốc seen với ảnh đánh giá. Suy luận từng ảnh độc lập. Bản chạy mới xác nhận kiểm tra độc lập theo lô, không huấn luyện, không gradient, không biến đổi ảnh để tăng điểm. Vẫn có phụ thuộc vào từ điển, các tham số từng chọn với Sketchy và cùng backbone.

Khóa `03770081bfc0` ghi mã băm của cả hai lượt Sketchy trước TU. Đây là lần kiểm tra giao thức khi đã từng xem TU. Không diễn giải là kiểm định trên dữ liệu chưa từng quan sát. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp với seed 42, lớp chung giữa hai split Sketchy nhận cùng trọng số trong một lần rút, TU là quần thể riêng. Khoảng điều kiện trên gallery, chưa hiệu chỉnh cho nhiều lần thử. [Bảng chênh lệch và độ nhạy khi bỏ từng lớp](paired.csv)

[Ext-1](results/explicit-sketchy_1.json) · [Ext-2](results/explicit-sketchy_2.json) · [TU](results/explicit-tuberlin.json) · [Mã xác minh](../../../experiments/fixed_prefix_routing/verify_replay.py)

Từ gốc repository, kiểm tra các tệp đã lưu bằng các lệnh sau. Bước đối chiếu tokenizer dùng gói open_clip đã cài với BPE của OpenAI. Các bước xác minh số liệu dùng tệp cục bộ.

```text
python -m experiments.fixed_prefix_routing.token_check
python -m experiments.fixed_prefix_routing.verify
python -m experiments.fixed_prefix_routing.verify_replay
python -m experiments.fixed_prefix_routing.verify_roles
python -m experiments.fixed_prefix_routing.verify_compare
python -m experiments.fixed_prefix_routing.verify_query
python -m pytest -q tests/test_fixed_prefix_routing.py
```

Để chấm lại trên Kaggle, dùng checkpoint và chỉ mục ảnh chuẩn theo [quy trình tái lập từ ảnh](../conditional-name-residual/README.md) cùng 4.096 mốc đã xác nhận. Lượt truy nguồn `forensics` dùng commit `5bd5265d`. Lượt `study` tạo bảng văn bản và lưu `encoded/text.pt` trong môi trường tính toán. Mỗi chương trình nhận mã commit đầy đủ, không gửi vector hoặc trọng số mô hình lên Git. Chạy trong một thư mục kết quả riêng. Đối số cuối của lần chuyển TU là mã băm của khóa vừa tạo tại chính lần chạy đó.

```text
python -m experiments.fixed_prefix_routing.study bc3d929d2d8deedeefde31d70b2f3ac44fb15cab
python -m experiments.fixed_prefix_routing.replay sketchy_1 5eec39ea36cbb8d9746046b250dbd89fa3054ca4
python -m experiments.fixed_prefix_routing.replay sketchy_2 5eec39ea36cbb8d9746046b250dbd89fa3054ca4
python -m experiments.fixed_prefix_routing.replay freeze 5eec39ea36cbb8d9746046b250dbd89fa3054ca4
python -m experiments.fixed_prefix_routing.replay tuberlin 5eec39ea36cbb8d9746046b250dbd89fa3054ca4 <sha256-cua-khoa>
```
