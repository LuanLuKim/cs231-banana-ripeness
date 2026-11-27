"""Phân loại 4 mức độ chín của chuối (đồ án CS231).

- ``preprocess`` : thu thập, loại trùng, chia tập theo nhóm, mask Otsu, lưu ảnh + manifest.csv
- ``features``   : đặc trưng màu 66 chiều (histogram + 6 thống kê mỗi kênh)
- ``evaluate``   : độ đo, std bootstrap, ma trận nhầm lẫn, định dạng results.csv chung
"""
