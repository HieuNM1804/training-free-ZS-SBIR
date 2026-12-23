# Không trừ moment kỳ vọng độc lập

[Kế hoạch và nguồn](avnull-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/avnull.py) · [Kết quả](avnull.txt) · [Tái lập](../../../experiments/ext1_pair_replay/avnull_report.py)

Ext‑1 phát triển, T4, `research/attention-value-independence`, nền e04f01ef40504c31c564b8cfdf6853175ac83488. Sai số đại số 6,08 × 10⁻¹⁸ hoặc nhỏ hơn. Ở 0,001, tỷ lệ E chọn ảnh sai là 45,974% [41,593, 50,405]. Ở 0,0001 là 43,729% [40,057, 47,548], với 14.088 truy vấn và 2.774.600 vị trí ảnh đúng có đủ hai ảnh sai kẹp sát. Cả hai chênh so với đọc đều có CI chứa 0. Không đạt điều kiện phát triển O−E. Đối chứng chỉ có điều kiện trên lân cận điểm Gram và không đo hiệu quả mAP.
