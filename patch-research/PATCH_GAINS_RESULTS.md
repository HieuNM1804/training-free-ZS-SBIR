# Thay FP bằng patch chọn theo AP trên nửa khác

**Hậu kiểm có nhãn**, chỉ photo mở rộng, mỗi nguồn một phiếu. Điểm AP của Ext-1 / Ext-2.

| Thang điểm | Ảnh đúng | Ảnh sai |
|---|---:|---:|
| Cosine | −1,98 / −6,25 | +15,84 / +25,41 |
| Trừ trung bình | +5,29 / +2,24 | +8,58 / +16,92 |

Chưa quy lợi ích cho riêng ảnh sai. CI chênh sau trừ trung bình chứa 0 ở Ext-1. Biên tăng trước đối thủ mạnh nhất 0,087 / 0,091, trước lớp sai khác 0,010 / 0,003. Cần đối chứng cùng góc.

[Lần đầu](patchstudy/patch_gains.py) lệch tối đa 0,0084 AP. [Tái lập](patchstudy/patch_gains_replay.py) dưới 5×10⁻¹⁴.

[Khóa](PATCH_GAINS_PROTOCOL.md) · [Ext-1](patchstudy/patch_gains_replay_1.json) · [Ext-2](patchstudy/patch_gains_replay_2.json)
