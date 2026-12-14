# Một từ phụ có thể đẩy toàn bộ photo đúng khỏi đầu bảng

Nhân điểm B1 mạnh với đồng thuận từ của CLS gốc làm mAP tăng từ 68,460 lên 74,322 ở Ext-1 và từ 69,887 lên 71,549 ở Ext-2. Cùng lúc, số truy vấn trượt hoàn toàn tăng 1.075 → 1.351 và 691 → 986. [Bảng điểm gốc](../lexical-miss-channel/README.md)

Ở **378/496 và 397/460** ca trượt mới, bỏ riêng phần chênh lệch giữa trung bình cộng và trung bình nhân của xác suất từ photo làm xuất hiện lại ít nhất một ảnh đúng trong top K. Phép thay đổi này cũng làm nhiều ảnh đúng khác tụt hạng. Trung bình số photo đúng trong top 100 giảm từ 75,76 xuống 69,60 và trong top 200 từ 140,60 xuống 120,88.

## Ba thành phần của điểm trùng từ

Một sketch và một photo có phân bố p và y trên V = 601 từ công khai, phân bố đều u. Đặt W = Σ p(w)y(w), r(w) = p(w)y(w)/W. Tách chính xác

```text
log(VW) = E + C + J
E = Σ (p(w) − u(w)) log y(w)
C = Σ u(w) log(V y(w)) = −KL(u || y)
J = log W − Σ p(w) log y(w) = KL(p || r)
```

- E đo mức ủng hộ tuyến tính theo hướng của truy vấn. Với y từ softmax, hằng số chung của logit tự triệt tiêu.
- C phạt ứng viên có xác suất thấp cho nhiều từ. Thành phần này giống nhau với mọi sketch truy vấn cùng photo.
- J cho phép một phần khối lượng của sketch giải thích photo. Nó lớn nếu dùng photo để cập nhật phân bố p làm tỷ lệ lựa chọn giữa các từ thay đổi mạnh. J bằng 0 khi p chọn một từ duy nhất. J cũng có thể lớn khi từ đứng đầu đã đúng. Không thể đồng nhất J với số lần chọn sai từ.

Đẳng thức là trường hợp rời rạc của [độ chênh giữa log bằng chứng và cận dưới biến phân](https://arxiv.org/abs/1907.08956). Phần phân tích riêng là tách tác động lên thứ hạng của 601 từ cố định, giữ dấu điểm hình học và so các bản vẽ khác nhau. Một thử nghiệm cũ của dự án thay từ điển và tính lại tử số, mẫu số trên nhiều tư thế. Thử nghiệm này giữ một ảnh gốc và chung từ điển.

## Chẩn đoán xếp hạng

G là cosine B1 k = 601, β = 30 ở cấu hình đơn giản. Cấu hình cục bộ dùng G gồm hai cosine và thừa số hiệp phương sai của [phương pháp chính](../local-lexical-agreement/README.md). Tính G nhân exp của tổng từng tập con của E, C, J. Dấu của G vẫn giữ nguyên. Khi dùng đủ ba phần, điểm bằng V lần GW, thứ hạng thực giữ nguyên. Bảng chỉ so thứ hạng trực tiếp, không đổi mAP chính thức. Không dùng nhãn trong điểm.

| Thành phần nhân vào G | B1, số trượt Ext-1 / Ext-2 | Cục bộ, số trượt Ext-1 / Ext-2 |
|---|---:|---:|
| Chưa thêm | 1.075 / 691 | 743 / 265 |
| E | 1.276 / 818 | 862 / 469 |
| C | 1.301 / 410 | 1.211 / 99 |
| E + C | 834 / 430 | 731 / 160 |
| J | 4.774 / 2.624 | 2.584 / 1.206 |
| E + J | 2.320 / 1.283 | 2.291 / 925 |
| C + J | 1.676 / 1.473 | 1.158 / 647 |
| E + C + J | 1.351 / 986 | 1.151 / 726 |

K = 100 / 200. Trượt khi có ít nhất K ảnh sai vượt nghiêm ngặt ảnh đúng tốt nhất. Danh sách trượt của hai điểm cuối cùng và B1 khớp từng dòng với precision bằng 0 của bộ chấm KD-SBIR. Sai số lớn nhất trong phép tách log và kiểm tra KL dưới 5 × 10⁻¹⁴. Số ảnh sai đứng trên ảnh đúng tốt nhất có thay đổi ở 13 / 6 truy vấn khi tính lại cấu hình đơn giản so với [lượt cũ](../photo-error-coupling/README.md), không đổi trường hợp trượt. Bên cục bộ khớp cả số lượng từng dòng.

[Phân rã](../../../tf_sbir/lexical_rank_decomposition.py) · [Mã kiểm tra ngưỡng](../../../experiments/lexical_rank_decomposition/study.py) · [Ext-1](results/factors-sketchy_1.json) · [Ext-2](results/factors-sketchy_2.json)

## Giữ nguyên hai ứng viên hay xếp hạng lại?

So với G của từng cấu hình, phép nhân W gây 496 / 460 ca trượt mới và cứu 220 / 165 ca của B1. Với cấu hình cục bộ, số tương ứng là 537 / 511 và 129 / 50.

Trong mỗi ca mới trượt, cố định ảnh đúng tốt nhất và ảnh sai thứ K sau khi nhân W. Hai điểm G này đều dương, nên có thể dùng hiệu log. Mỗi số trong bảng là trung bình hiệu của ảnh đúng trừ ảnh sai. Cột cuối đếm trường hợp hiệu log đổi dấu sau khi trừ J, giữ nguyên hai ứng viên.

| Cấu hình | log G | E | C | J | Đảo cặp cố định |
|---|---:|---:|---:|---:|---:|
| B1 Ext-1 | +0,084 | +0,204 | +0,873 | −1,617 | 365 / 496 |
| B1 Ext-2 | +0,074 | −0,047 | +1,222 | −1,784 | 337 / 460 |
| Cục bộ Ext-1 | +0,143 | +0,011 | +0,996 | −1,600 | 386 / 537 |
| Cục bộ Ext-2 | +0,155 | −0,149 | +1,537 | −2,063 | 371 / 511 |

Khi bỏ J và xếp hạng lại mọi ứng viên, số ca được cứu trong nhóm này là 378 / 397 và 459 / 475. Hai phép thử khác nhau vì ảnh đúng tốt nhất và ảnh sai thứ K đều có thể thay đổi. Mức trung bình có điều kiện theo ca trượt là mô tả lỗi. Không dùng các thành phần này để dự đoán nhãn.

## Bản vẽ khác của cùng photo có gây cùng lỗi?

Với từng ca trượt mới của B1, tính tỷ lệ trong tất cả bản vẽ khác cùng nguồn, sau đó lấy trung bình theo truy vấn gốc. Mỗi truy vấn có đối chứng là mọi bản vẽ thuộc photo khác cùng lớp. Mỗi bản vẽ đã được chấm độc lập. Từ giải thích cho một cặp là từ có p(w)y(w) lớn nhất. Photo sai ở đây là photo sai điểm cao nhất.

| Kết quả ở bản vẽ khác | Cùng nguồn Ext-1 / Ext-2 | Khác nguồn cùng lớp Ext-1 / Ext-2 |
|---|---:|---:|
| Từ tìm thấy sang trượt sau khi thêm W | 10,52% / 10,61% | 4,93% / 6,88% |
| Trượt sau khi thêm W | 23,15% / 21,33% | 12,83% / 13,96% |
| Đứng đầu nhóm sai vẫn cùng lớp sai | 22,21% / 23,48% | 18,99% / 18,99% |
| Đứng đầu nhóm sai vẫn đúng tệp photo sai cũ | 3,29% / 3,72% | 1,26% / 1,30% |
| Cùng từ giải thích cho photo sai đứng đầu của từng truy vấn | 7,58% / 6,81% | 2,94% / 2,60% |
| Vẫn trượt mới và cùng từ giải thích photo sai | 2,68% / 1,64% | 0,92% / 0,59% |

Mức tăng xác suất trượt mới khi cùng nguồn là +5,59 [3,50, 7,44] / +3,72 [2,43, 5,52] điểm phần trăm. Với cấu hình cục bộ, xác suất cùng nguồn là 10,97% / 12,69%, cao hơn đối chứng +5,40 [3,48, 7,60] / +5,35 [2,43, 8,32] điểm phần trăm. Lỗi có thành phần lặp theo vật thể, nhưng hiếm khi lặp đúng ứng viên sai. Một bản vẽ khác không phải bằng chứng về cách nghĩ của chính người vẽ ban đầu.

[Mã đo](../../../experiments/lexical_rank_decomposition/redraw.py) · [Ext-1](results/redraw-sketchy_1.json) · [Ext-2](results/redraw-sketchy_2.json)

Toàn bộ 14.179 / 12.694 sketch, 17.100 / 12.552 photo giữ mọi bản sao. Từng descriptor dùng một ảnh, trọng số CLIP ViT-B/32 đóng băng, 601 từ công khai. Nhánh cục bộ có 4.096 mốc photo seen. Không huấn luyện, không gradient hay cập nhật qua gallery. ID và lớp dùng ở bước phân tích. Hai T4 Kaggle, seed 42, bootstrap 5.000 lần theo lớp. Hai split thăm dò có bốn lớp chung, chưa hiệu chỉnh khoảng 95% cho nhiều so sánh.

```powershell
python -m experiments.lexical_rank_decomposition.verify
python -m pytest -q tests/test_lexical_rank_decomposition.py
```
