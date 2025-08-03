# 🏕️ Hướng dẫn sử dụng Tent cho Fundus Segmentation

## 📖 Tổng quan

Tent (Test-Time Training) là một phương pháp thích ứng model trong quá trình test để cải thiện hiệu suất trên domain mới mà không cần retrain toàn bộ model.

## 🎯 Cách hoạt động của Tent

1. **Cấu hình model**: Chỉ cho phép cập nhật các tham số BatchNorm
2. **Tối ưu hóa entropy**: Giảm thiểu entropy của dự đoán để tăng độ tin cậy
3. **Thích ứng online**: Cập nhật model theo từng batch dữ liệu

## 🚀 Cách sử dụng

### 1. Demo nhanh (Khuyến nghị cho người mới)

```bash
cd tent
python demo_tent.py
```

Script này sẽ:
- Load model pre-trained từ Domain3
- Test trên Domain1 (target domain)
- So sánh kết quả baseline vs Tent
- Tạo visualization trong thư mục `demo_results/`

### 2. Test đầy đủ với visualization

```bash
python tent_with_visualization.py \
    --model-path "/home/s12gb-3/manh/run/PPL/logs_train/Domain3/20250507_190048.313115/checkpoint_100.pth.tar" \
    --target-domain Domain1 \
    --num-epochs 10 \
    --visualize
```

### 3. Test nhanh

```bash
python quick_tent_test.py
```

## 📊 Kết quả và Visualization

### Cấu trúc thư mục kết quả:
```
results/
├── Domain1/
│   ├── tent_adaptation.log          # Log chi tiết
│   ├── best_tent_model.pth          # Model tốt nhất
│   └── visualizations/              # Hình ảnh visualization
│       ├── epoch_1_batch_0_img_0_visualization.png
│       ├── epoch_1_batch_0_img_0_pred.png
│       ├── epoch_1_batch_0_img_0_gt.png
│       └── epoch_1_batch_0_img_0_overlay.png
```

### Ý nghĩa các file visualization:
- **Original Image**: Ảnh gốc
- **Prediction**: Kết quả dự đoán (trắng = disc, xám = cup)
- **Ground Truth**: Nhãn thực tế
- **Overlay**: Dự đoán + đường viền ground truth (đỏ = cup, xanh = disc)

## ⚙️ Tham số quan trọng

### Model Configuration:
- `--model-path`: Đường dẫn đến model pre-trained
- `--target-domain`: Domain đích để thích ứng (Domain1, Domain2, Domain4)

### Tent Parameters:
- `--lr`: Learning rate (mặc định: 5e-4)
- `--num-epochs`: Số epoch thích ứng (mặc định: 10)
- `--batch-size`: Batch size (mặc định: 4)

### Visualization:
- `--visualize`: Bật chế độ tạo visualization
- `--threshold`: Ngưỡng segmentation (mặc định: 0.75)

## 📈 Metrics được tính

- **Dice Coefficient**: Độ chính xác segmentation
- **ASSD (Average Symmetric Surface Distance)**: Khoảng cách trung bình giữa prediction và ground truth

## 🔧 Troubleshooting

### Lỗi thường gặp:

1. **CUDA out of memory**:
   ```bash
   # Giảm batch size
   --batch-size 1
   ```

2. **Model not found**:
   ```bash
   # Kiểm tra đường dẫn model
   ls /path/to/your/model.pth.tar
   ```

3. **Dataset not found**:
   ```bash
   # Kiểm tra cấu trúc thư mục
   ls /home/s12gb-3/manh/run/Datasets/Fundus/Domain1/test/ROIs/
   ```

### Kiểm tra GPU:
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")
```

## 🎨 Tùy chỉnh Visualization

### Thay đổi màu sắc:
```python
# Trong hàm create_visualization
pred_vis[disc] = [255, 255, 255]  # Màu trắng cho disc
pred_vis[cup] = [150, 150, 150]   # Màu xám cho cup
```

### Thay đổi kích thước:
```python
fig, axes = plt.subplots(2, 2, figsize=(12, 10))  # Thay đổi figsize
```

## 📚 Tài liệu tham khảo

- [Tent Paper](https://openreview.net/forum?id=uXl3bZLkr3c)
- [Original Tent Repository](https://github.com/DequanWang/tent)

## 🤝 Đóng góp

Nếu bạn gặp vấn đề hoặc có đề xuất cải thiện, hãy tạo issue hoặc pull request.

---

**Lưu ý**: Tent hoạt động tốt nhất khi có sự khác biệt domain giữa training và test data. Hiệu quả có thể khác nhau tùy thuộc vào mức độ domain shift. 