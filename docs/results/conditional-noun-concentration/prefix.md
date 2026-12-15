# Lợi thế trước hai ảnh sai gần nhất đi đâu khi tính AP?

Giữ nguyên [pilot có dấu](change.md), điểm S, S(1+H) và S(1−H), danh sách ảnh và cách chấm. Có hai dự đoán đặt trước. H1 cho rằng lợi thế trước hai đối thủ gần nhất không giữ được khi tính đóng góp AP của mọi photo đúng đầu bảng có đối chứng. H2 cho rằng truy vấn thiếu đối chứng đầu bảng làm giảm mAP trên mỗi split. Đối chứng cần ảnh sai ở cả hai phía điểm S dương, nên thiếu đối chứng cũng có thể do đầu bảng đã hoàn toàn đúng.

## Đẳng thức từng hạng

Tại hạng k, gọi nₖ là số ảnh đúng từ 1 đến k, hₖ là chỉ báo ảnh đúng tại k, K là độ dài bảng khi tính AP. Đặt F(n)=n(n+1)/2. Khi có thêm một ảnh đúng, F tăng đúng nₖ. Do đó

```text
A = Σ hₖ nₖ/k = Σ_{k<K} F(nₖ)/(k(k+1)) + F(n_K)/K
d = 1/max(n_K,1)
AP = d A
ΔAP = mean(d) ΔA + mean(A) Δd
ΔF(nₖ) = (nₖ mới + nₖ cũ + 1) Δnₖ/2
```

mean ở đây lấy trung bình hai bảng của chính truy vấn đó. Với Ext-1, K là toàn gallery, d và n_K bất biến. Với Ext-2, K=200 và d thay đổi theo số ảnh đúng trong 200 ảnh được trả về theo bộ chấm đã dùng. Tách hạng K khỏi tổng để không tính hai lần.

| Thay đổi so với S, điểm AP | Hạng đầu | Hạng sau | Hạng K | Mẫu số | Tổng | ΔP |
|---|---:|---:|---:|---:|---:|---:|
| Ext-1 cộng H | +0,0883 | −0,3643 | 0 | 0 | −0,2761 | +0,6188 |
| Ext-1 trừ H | −0,0801 | −0,1585 | 0 | 0 | −0,2386 | −0,6338 |
| Ext-2 cộng H | −0,7965 | 0 | −0,3044 | +1,1457 | +0,0448 | −0,0551 |
| Ext-2 trừ H | −0,0675 | 0 | −0,2751 | −0,3090 | −0,6516 | −0,3594 |

Hạng đầu là 1 đến 100 / 199. Hạng sau bắt đầu từ 101 trên Ext-1 và kết thúc trước K. Khi cộng H, Ext-1 được lợi ở 100 hạng đầu, mất nhiều hơn ở sau. Với Ext-2, riêng thay đổi tử số đã nhân mean(d) cho −1,1009 điểm. Phần thay đổi mẫu số bù hết và nhỉnh hơn 0,0448. Đây là phân tích theo định nghĩa AP đang dùng. Không đổi bộ chấm hoặc tối ưu theo mẫu số.

## Ảnh nào hưởng lợi?

Giữ cố định nhóm của từng photo theo bảng S trước thay đổi. Có thể phân bổ Δnₖ cho từng nhóm photo đúng rồi cộng lại. Cũng có thể tính trực tiếp phần đóng góp của từng photo đúng vào AP ban đầu và AP sau cùng. Hai cách cộng lại cùng tổng, nhưng một ảnh đi qua ảnh đúng khác có thể đổi cách phân bổ. H1 được kiểm tra theo cả hai cách để tránh phụ thuộc diễn giải.

| Đóng góp của photo đúng ban đầu trong cửa sổ và có đối chứng, cộng H | Ext-1 | Ext-2 |
|---|---:|---:|
| Theo từng Δnₖ, kể cả hạng K, chưa tính thay đổi mẫu số | +0,011 [−0,047, 0,064] | −5,203 [−7,702, −2,980] |
| Trực tiếp theo các ảnh đúng, gồm cả thay đổi mẫu số | +0,085 [0,055, 0,118] | −4,090 [−5,654, −2,771] |

Trên Ext-2 nhiều ảnh vào và ra khỏi top 200. Hai nhóm ban đầu ngoài cửa sổ đóng góp trực tiếp +4,710 và +2,546 điểm, phần lớn bù cho khoản mất ở hai nhóm bên trong. Chênh lệch theo nhóm chịu ảnh hưởng của việc phân nhóm theo bảng gốc. Không suy diễn rằng đảo hạng giữa hai photo đúng làm giảm AP.

## Truy vấn nào hưởng lợi?

| Cộng H | Truy vấn | Đầu bảng đúng toàn bộ trước → sau | ΔAP trung bình trong nhóm | Đóng góp vào trung bình chung |
|---|---:|---:|---:|---:|
| Ext-1 có đối chứng | 241 | 0 → 24 | +0,688 [0,131, 1,244] | +0,207 |
| Ext-1 còn lại | 559 | 500 → 492 | −0,692 [−1,137, −0,321] | −0,483 |
| Ext-2 có đối chứng | 437 | 0 → 30 | +0,065 [−1,249, 1,633] | +0,042 |
| Ext-2 còn lại | 235 | 200 → 189 | +0,007 [−0,005, 0,023] | +0,003 |

H1 chỉ đúng trên Ext-2. H2 chỉ đúng trên Ext-1. Không có dấu hiệu nhất quán để biến phép đo lân cận thành một quy tắc tính điểm chung. Các nhóm có đối chứng dùng nhãn sau chấm, không thể dùng để chọn dấu theo truy vấn khi suy luận.

Lượt đầu `bee4368d` lấy P theo 100 vị trí đầu của thứ tự mAP@all. Đồng điểm khiến ΔP khác bộ chấm ở hai truy vấn cho dấu cộng và ba cho dấu trừ trên Ext-1. Lượt `28e932c6` gọi riêng topk(100) như bộ chấm. Hai lượt giữ nguyên mọi thành phần AP, chênh lệch với AP và ΔP gốc dưới 0,000001 theo thang 0 đến 1. Giữ cả hai bản kết quả. Khoảng 95% lấy mẫu lại theo lớp, không hiệu chỉnh chọn nhiều giả thuyết.

[Mã chạy](../../../experiments/conditional_noun_concentration/prefix.py) · [Phân rã](../../../tf_sbir/collision_prefix.py) · [Ext-1](results/prefix_v2-sketchy_1.json) · [Ext-2](results/prefix_v2-sketchy_2.json) · [Lượt đầu Ext-1](results/prefix-sketchy_1.json) · [Lượt đầu Ext-2](results/prefix-sketchy_2.json)

```text
python -m experiments.conditional_noun_concentration.verify_prefix
```
