# Sketchy Ext‑1 và Ext‑2 · P235 đến P555

[Nhật ký nghiên cứu](tien-do-80.md) · [Cấu hình toàn tập P376](P376/README.md) · [Đối chứng chọn ngẫu nhiên P555](P555/README.md) · [SHA-256](archive-sha256.json)

Cả hai split đều dùng để phát triển. Mỗi hàng liên kết đến điểm chi tiết và commit của phương pháp. Điểm trong bảng là mAP theo phần trăm. Các trần dùng nhãn như [P539](P539/README.md) chỉ phục vụ chẩn đoán.

## Toàn tập · 14.179 và 12.694 sketch

| Đợt | Phương án | Ext‑1 @all | Ext‑2 @200 | Nhánh |
|---|---|---:|---:|---|
| [P241](P241/scores.csv) | `Route_Route` | 76.469 | 73.458 | [cls-pair-effect](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/ac4d55e89b577eeca23fe750796949a6941d21fe) |
| [P249](P249/scores.csv) | `DD` | 76.251 | 74.527 | [text-mediation](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/2cb923db8fb36d9c32022694db7a2cad6ea0fd2a) |
| [P376](P376/scores.csv) | `natural49` | 76.442 | 75.322 | [sketch-full-query-control](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/146765dfbfb4c30273d5df104bae7f957c19f23a) |

## Mẫu · 1.000 và 840 sketch

DD trên cùng mẫu đạt 76,42 và 74,51. Mỗi split dùng 40 sketch mỗi lớp và toàn bộ gallery.

| Đợt | Phương án | Ext‑1 @all | Ext‑2 @200 | Nhánh |
|---|---|---:|---:|---|
| [P497](P497/scores.csv) | `coupled` | 76.628 | 74.443 | [sketch-coupled-read](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/fd693b497c00abc6ae5100483e3f80b456d958a2) |
| [P499](P499/scores.csv) | `intercept` | 75.779 | 74.264 | [sketch-text-intercept](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/0ddddf17112ae52ec9cca15ca559861f791b36db) |
| [P512](P512/scores.csv) | `boundary` | 76.097 | 72.500 | [sketch-lexical-boundary](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/d0867ab45c4004ebf0fc8ec53346a944d0b70d3b) |
| [P520](P520/scores.csv) | `conditional` | 72.294 | 70.655 | [sketch-conditional-tail](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/0c62978a9bea9013d693fa2e79dd135e1c81fe55) |
| [P535](P535/scores.csv) | `residual` | 74.632 | 73.448 | [sketch-affine-residual](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/e57991dc4df0be76f79b9c981d2a35b3a06316ef) |
| [P536](P536/scores.csv) | `equal` | 48.636 | 57.408 | [sketch-equal-routing](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/02045898f1773d58297b1ab11b83b08320406130) |
| [P538](P538/scores.csv) | `heldout` | 74.092 | 71.357 | [sketch-heldout-read](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/7c23bef799a0603d33f899f6bc29d6fb8c61ee56) |
| [P544](P544/scores.csv) | `conditional` | 63.100 | 62.694 | [sketch-censored-read](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/390519c43a35e4a196b2220d81c687f37876deb8) |
| [P554](P554/scores.csv) | `native` | 71.684 | 69.803 | [sketch-native554](https://github.com/HieuNM1804/training-free-ZS-SBIR/commit/10372b9999a34b9a1816f7a9987c6722587eee2c) |

## Phạm vi lưu trữ

Tệp SHA-256 liệt kê 6.272 tệp nguồn và kết quả được sao lưu. P235 và P236 chỉ gồm mã, bảng và báo cáo chọn lọc. Một số gói tạm, log lỗi và bộ nhớ đệm được lược bỏ. Các phép chạy lại trên GPU cần môi trường Kaggle riêng, CLIP ViT‑B/32 và dữ liệu chuẩn. Kho này không phân phối ảnh, checkpoint hay thông tin xác thực.
