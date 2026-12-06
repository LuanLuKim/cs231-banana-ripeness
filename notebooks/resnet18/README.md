# `resnet18.ipynb`: ResNet18 (fine-tune) + Grad-CAM

Mô hình học sâu để so với 2 mô hình đặc trưng thủ công (`svm_color`, `hog_svm`). Mạng tự học đặc trưng
từ ảnh, rồi Grad-CAM cho thấy mạng nhìn vào đâu khi quyết định.

```
ảnh 224×224 ──► ResNet18 (trọng số ImageNet) ──► Linear(512, 4) ──► nhãn
```

## Chạy trên Kaggle

1. Đã chạy notebook `preprocessing` (output có `manifest.csv`, `images/`, `masks/`).
2. Tạo notebook mới, **File → Import Notebook** → chọn `resnet18.ipynb`.
3. **Settings → Accelerator = GPU (T4 hoặc P100)**, **Internet = On** (tải trọng số ImageNet).
4. **Add Input** = output của notebook `preprocessing`. Sửa `DATA_DIR` ở mục 1.
5. **Run All**. Mặc định 2 chế độ mask × 2 cách chia × 3 seed = 12 lần train × 10 epoch. Xong thì **Save Version**.

## Notebook làm gì

| Mục | Nội dung |
|---|---|
| 1. Tham số | Đường dẫn, số seed, số epoch, batch size, learning rate |
| 2. Hàm dùng chung | Đọc ảnh / manifest, độ đo + std bootstrap, ma trận nhầm lẫn (giống các notebook SVM, nên `results.csv` cùng định dạng) |
| 3. Đọc dữ liệu | Đọc `manifest.csv` (`load_manifest`) |
| 4. Dataset | `BananaDataset` đọc ảnh theo manifest; tăng cường dữ liệu cho train |
| 5. Huấn luyện | `make_model`, `train`, `predict`; vòng lặp qua (cách chia, seed); đường học |
| 6. Kết quả | Bảng từng seed (± std bootstrap) và trung bình ± std giữa các seed |
| 7. Seed tốt nhất | Chọn theo **val**, ma trận nhầm lẫn, F1 từng lớp |
| 8. Grad-CAM | Hình vùng nóng trên ảnh test; tỉ lệ Grad-CAM nằm trong mask Otsu |

### Chi tiết huấn luyện

- **Mô hình:** `torchvision.models.resnet18(weights=IMAGENET1K_V1)`, thay lớp `fc` cuối (1000 lớp) bằng `Linear(512, 4)`,
  rồi huấn luyện tiếp **toàn bộ** mạng (fine-tune) với learning rate nhỏ `1e-4`.
- **Tăng cường dữ liệu (chỉ train):** lật ngang, lật dọc, cắt ngẫu nhiên 80–100% diện tích. **Không đổi màu** (ColorJitter),
  vì màu vỏ là thông tin chính để phân biệt độ chín.
- **Ảnh vào, 2 chế độ** (`USE_MASK = [True, False]`, giống 3 notebook SVM):
  - **không mask**: ảnh đầy đủ;
  - **có mask**: tô đen pixel ngoài mask Otsu (`apply_mask`) **trước** khi tăng cường. Ảnh có mask thất bại giữ nguyên.

  Hai chế độ dùng cùng seed, tập và tham số, nên khác biệt chỉ do tách nền. Sau đó chuẩn hoá theo mean / std của ImageNet.
- **Hàm mất mát:** `CrossEntropyLoss` có trọng số lớp = n / (4 × số ảnh lớp) trên train (giống `class_weight="balanced"` của SVM).
- **Tối ưu:** `AdamW` (weight decay `1e-4`), learning rate giảm dạng cosine theo epoch.
- **Chọn epoch:** sau mỗi epoch tính macro-F1 trên **val**, giữ trọng số của epoch tốt nhất. Test / external không dùng để chọn gì cả.
- **Nhiều seed:** mạng nơ-ron có ngẫu nhiên (khởi tạo lớp cuối, thứ tự batch, tăng cường), nên chạy 3 seed và báo
  **mean ± std giữa các seed**.

Hai cách chia `mixed` / `external`: xem `../svm_color/README.md`.

### Grad-CAM (Selvaraju et al., 2017)

Hàm `grad_cam` viết ngay trong notebook (khoảng 20 dòng, dùng hook của PyTorch):

1. Lấy bản đồ đặc trưng `A` của `layer4` (512 × 7 × 7) và gradient của điểm lớp dự đoán theo `A`.
2. Trọng số mỗi kênh = trung bình gradient trên 7 × 7.
3. Tổng có trọng số các kênh → ReLU → phóng về 224 × 224 → chuẩn hoá về 0..1.

Ngoài hình minh hoạ, notebook tính **tỉ lệ Grad-CAM nằm trong mask Otsu** so với diện tích mask, theo từng dataset.
Tỉ lệ trong mask lớn hơn hẳn diện tích mask → mô hình nhìn vào quả chuối; xấp xỉ nhau → mô hình có thể đang dựa vào nền
(dấu hiệu "học tắt" theo dataset).

## Kết quả lưu ở `/kaggle/working/resnet18/`

| File | Nội dung |
|---|---|
| `results.csv` | Cùng định dạng với các notebook SVM (notebook `compare` đọc file này); `config = <mask\|nomask>_seed<số>`, thêm cột `use_mask`, `seed`, `best_epoch` và các cột tốc độ (bảng dưới) |
| `mask_compare.csv` | macro-F1 trung bình 3 seed (± std giữa seed) của có mask / không mask trên test và external, cột `delta` |
| `mask_examples.png` | Ảnh mẫu: ảnh đầy đủ và ảnh đã tô nền |
| `history.csv`, `learning_curves.png` | Loss train, macro-F1 val, thời gian, ảnh / giây, % chờ dữ liệu theo epoch |
| `confusion_best.png` | Ma trận nhầm lẫn của seed tốt nhất (test và external) |
| `gradcam.png` | Ảnh test và Grad-CAM, 3 ảnh mỗi lớp |
| `resnet18_<mask\|nomask>_<cách chia>_seed<số>.pt` | Trọng số mô hình (để chạy lại Grad-CAM mà không cần huấn luyện lại) |

**Đo tốc độ** (mọi phép đo dùng `time.perf_counter()`):

| Ở đâu | Đo gì | Đọc thế nào |
|---|---|---|
| Mục 4, *Tốc độ chuẩn bị ảnh* | ms / ảnh của `read` (đọc + giải mã), `mask` (đọc mask + tô nền), `transform` (tăng cường + chuẩn hoá), 1 tiến trình, `N_TIMING` ảnh | `NUM_WORKERS × 1000 / tổng ms` = số ảnh / giây DataLoader chuẩn bị được tối đa |
| Log mỗi epoch, `history.csv` | `train_seconds`, `val_seconds`, `images_per_second`, `data_wait_percent` (% thời gian GPU đứng chờ DataLoader) | Chờ dữ liệu cao (vd. > 30 %) → nghẽn ở đọc ảnh, tăng `NUM_WORKERS`; thấp → GPU là giới hạn. Epoch 1 cao hơn vì khởi động tiến trình đọc |
| `results.csv` | `train_seconds` (cả lần train), `images_per_second` (trung vị các epoch), `data_wait_percent` (trung bình, bỏ epoch 1), `predict_ms_per_image` (dự đoán cả loạt, gồm đọc ảnh), `predict_single_ms` (mô hình dự đoán 1 ảnh, batch = 1, không gồm đọc ảnh) | So tốc độ với 3 notebook SVM (`extract_ms_per_image`, `predict_single_ms`) |

Grad-CAM (mục 8) chỉ chạy trên mô hình **không mask**: mô hình có mask không thấy nền nên kiểm tra "có nhìn vào nền
không" không có ý nghĩa.

## Muốn thử thêm

Sửa mục 1: `EPOCHS = 15`, `LR = 3e-4`. Khi đã biết chế độ nào tốt hơn, để `USE_MASK = [True]` (hoặc `[False]`) cho
nhanh gấp đôi; Grad-CAM cần có `False`.

## Công trình liên quan (cách làm tương tự)

Các bài báo về phân loại độ chín chuối có cách làm tương tự notebook này. Ghi lại để đối chiếu và trích dẫn trong báo cáo (phần *công trình liên quan*).

| Bài báo | Giống | Khác |
|---|---|---|
| Saranya et al. (2021) | CNN phân loại **4 mức chín**, so với CNN dùng **học chuyển giao** (transfer learning) | Đề xuất kiến trúc CNN riêng |
| Chuquimarca et al. (2023) | CNN phân loại 4 mức chín trên dataset `BananaRipeness_GitHub` (cùng dataset với nhóm) | CNN đơn giản tự thiết kế, huấn luyện thêm bằng ảnh tổng hợp |
| Baglat et al. (2023) | Tổng quan: so sánh học nông (SVM, ANN) và học sâu (CNN) cho bài toán này | Bài tổng quan, không phải mô hình cụ thể |

- Saranya, N., Srinivasan, K., & Pravin Kumar, S. K. (2021). Banana ripeness stage identification: a deep learning approach. *Journal of Ambient Intelligence and Humanized Computing*. doi:10.1007/s12652-021-03267-w
- Chuquimarca, L. E., Vintimilla, B. X., & Velastin, S. A. (2023). Banana ripeness level classification using a simple CNN model trained with real and synthetic datasets. *VISIGRAPP 2023 — VISAPP*, 536–543. doi:10.5220/0011654600003417
- Baglat, P., Hayat, A., Mendonça, F., Gupta, A., Mostafa, S. S., & Morgado-Dias, F. (2023). Non-destructive banana ripeness detection using shallow and deep learning: A systematic review. *Sensors*, 23(2), 738. doi:10.3390/s23020738

## Tham khảo

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*, 770–778.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV 2017*, 618–626.
- PyTorch tutorial: [Transfer Learning for Computer Vision](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
  (cấu trúc vòng huấn luyện fine-tune và chọn mô hình theo val tham khảo từ đây, viết lại gọn hơn).
- torchvision: [`resnet18`](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
