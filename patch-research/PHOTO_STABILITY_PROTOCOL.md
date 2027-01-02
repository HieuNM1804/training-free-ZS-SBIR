# Một từ có đại diện cho photo?

[Nhóm mạnh](WEAK_COALITION_RESULTS.md) do AP ≥50 trên nửa gallery kia cho lớp của photo, chỉ dùng trong đánh giá. Xét 32 từ đầu B, bỏ tên thật. Với cùng một từ, ghép hai photo kề log xác suất B, chênh ≤0,01, khác trạng thái mạnh. Báo cả các cặp sát nhau khi bỏ điều kiện 0,01.

Theo [kiểm tra attention](https://aclanthology.org/P19-1282/), lấy log xác suất FP thấp nhất khi bỏ một trong 49 kết nối patch cuối. Không đổi pixel. So FP nguyên, độ giảm, B, patch mạnh nhất. Cân bằng hai chiều hạng theo từng từ. Chỉ phát triển nếu cận dưới CI95 so FP dương trên cả hai split. [Phép bỏ kết nối](PATCH_MARGINAL_PROTOCOL.md).
