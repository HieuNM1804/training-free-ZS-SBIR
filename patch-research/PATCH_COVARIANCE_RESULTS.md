# Hướng FP của photo và độ phân tán trên sketch

Tỷ lệ chọn đúng giữa hai ảnh liền hạng (%). Cột sketch đo phần năng lượng của 49 đóng góp nằm ngoài FP sketch hướng tới FP photo. Cột photo đổi vai hai ảnh.

|Hạng|So hai ma trận|Sketch|Photo|
|---|---:|---:|---:|
|FP 1–200|51,54 / 51,88|58,78 / 56,72|47,83 / 49,32|
|FP 201–1000|53,00 / 51,90|52,93 / 53,85|65,80 / 59,76|
|P376 1–200|52,14 / 51,07|60,06 / 55,52|52,78 / 48,59|
|P376 201–1000|57,70 / 53,35|51,59 / 51,31|65,75 / 58,67|

Dừng so hai ma trận. Trong top 200, chỉ cột sketch có cận dưới CI95 trên 50 ở cả bốn phép đo. Cần kiểm tra mAP.

[Khóa](PATCH_COVARIANCE_PROTOCOL.md) · [Trích](patchstudy/write_encode.py) · [Đo](patchstudy/write_covariance.py) · [Ext-1](patchstudy/write_covariance_1.json) · [Ext-2](patchstudy/write_covariance_2.json)
