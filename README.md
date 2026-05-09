# 🔐 Ransomware Entropy Research & Crypto Detection

> **Nghiên cứu: Sử dụng Trí Tuệ Nhân Tạo & Phân Tích Hành Vi Đa Tầng Trong Phát Hiện Ransomware**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)](https://scikit-learn.org)
[![scipy](https://img.shields.io/badge/scipy-1.11%2B-blueviolet?logo=scipy)](https://scipy.org)
[![CustomTkinter](https://img.shields.io/badge/GUI-CustomTkinter-blueviolet)](#)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![PTIT](https://img.shields.io/badge/Đơn%20vị-PTIT%20Lab%20ATTT-red)](https://ptit.edu.vn)

---

## 📋 Giới thiệu

Dự án này là kết quả nghiên cứu học thuật cho học phần **Mật mã học cơ sở** tại **Học viện Công nghệ Bưu chính Viễn thông (PTIT)**. Hệ thống đề xuất một **Engine phát hiện Ransomware kiến trúc 4 tầng** tiên tiến, kết hợp giữa:
1. **Phân tích Heuristic/Toán học** (Shannon Entropy, Chi-Square, RC4 Bias, Index of Coincidence).
2. **Học máy (Machine Learning)** dự đoán trực tiếp họ thuật toán mã hóa (Crypto Family).
3. **Phân tích hành vi thời gian thực (Temporal Analysis)** (Phát hiện bùng nổ entropy, spam đổi tên file).
4. **Cơ chế Hợp nhất Điểm số (Score Fusion)** có tính năng vùng xám (Abstain) chống báo động giả triệt để.

### Kết quả nổi bật
- **Phát hiện đa dạng thuật toán**: AES (CBC/CTR/ECB), ChaCha20, Salsa20, RC4, RSA, mã hóa lai (Hybrid).
- **Loại bỏ False Positive (Báo động giả)**: Phân biệt chính xác file nén hợp lệ (ZIP, PDF, JPEG) và file bị Ransomware mã hóa.
- **Giao diện đồ họa (GUI)**: Hiện đại, chuyên nghiệp, hỗ trợ quét file/thư mục và theo dõi tiến trình thời gian thực.

---

## 🏗️ Kiến trúc Đa tầng (Multi-layer Architecture)

Hệ thống được thiết kế chia làm 4 tầng độc lập để bổ trợ lẫn nhau, mô phỏng cơ chế của các phần mềm EDR hiện đại:

1. **Tầng 1: Heuristic & Static Analysis (`crypto_detector.py`)**
   - Trích xuất tín hiệu toán học: IV/Nonce, Block alignment, Autocorrelation, RC4 Bias...
   - Khớp luật (Rule engine): Ưu tiên phát hiện các chữ ký rõ ràng (WannaCry) hoặc suy luận logic mạnh.
2. **Tầng 2: Machine Learning (`crypto_family_model.py`)**
   - Sử dụng **Random Forest** phân loại 4 nhóm: `aes_like`, `stream_like`, `xor_like`, `not_encrypted`.
3. **Tầng 3: Temporal & Process Context (`crypto_temporal.py`)**
   - Sử dụng cửa sổ trượt (Sliding Window - 50s) theo dõi hành vi mã hóa hàng loạt.
   - Bắt quả tang hành vi "Spam Rename" (đổi tên hàng loạt) và bùng nổ file entropy cao.
4. **Tầng 4: Score Fusion (`crypto_fusion.py`)**
   - Kết hợp trọng số từ Heuristic + ML + Temporal. Đưa ra phán quyết cuối cùng chống nhiễu.

*(Các sơ đồ kiến trúc chi tiết được lưu trong các file `crypto_architecture.png` và `crypto_heuristic_micro.png`)*

---

## 📁 Cấu trúc thư mục

```text
ransomware-entropy-research/
│
├── core/                                  ← Lõi thuật toán (Engine)
│   ├── analyzer.py                        # Phân tích luồng quét thời gian thực
│   ├── crypto_detector.py                 # Tầng 1: Phân tích Heuristic thuật toán
│   ├── crypto_family_model.py             # Tầng 2: ML phân loại Crypto Family
│   ├── crypto_temporal.py                 # Tầng 3: Theo dõi hành vi Temporal
│   ├── crypto_fusion.py                   # Tầng 4: Hợp nhất điểm số (Score Fusion)
│   ├── entropy.py                         # Tính toán Shannon Entropy tốc độ cao
│   └── ...
│
├── gui/                                   ← Giao diện người dùng (CustomTkinter)
│   ├── app.py                             # Giao diện chính
│   └── workers.py                         # Luồng Threading quét ngầm
│
├── data/                                  ← Dữ liệu & Mô hình lưu trữ
│   ├── crypto_family_model.pkl            # Mô hình Random Forest đã huấn luyện
│   └── ransomware_dataset.csv             # Dataset đặc trưng
│
├── ransomware_gui.py                      ← 🚀 ENTRY POINT: Chạy ứng dụng (Giao diện)
├── ransomware_entropy_detector.py         ← 🚀 ENTRY POINT: Chạy ứng dụng (Dòng lệnh CLI)
└── train_crypto_family_model.py           ← Script huấn luyện lại mô hình ML
```

---

## 🚀 Hướng dẫn sử dụng

### 1. Yêu cầu hệ thống
- Python **3.10+**
- OS: Windows / Linux / macOS (Khuyến nghị Windows để test thực tế).

### 2. Cài đặt môi trường
```bash
git clone <repo>
cd ransomware-entropy-research

# Tạo môi trường ảo (Khuyến nghị)
python -m venv .venv
.venv\Scripts\activate  # Trên Windows

# Cài đặt thư viện
pip install numpy pandas scikit-learn matplotlib seaborn joblib scipy psutil customtkinter
```

### 3. Chạy phần mềm
**Chế độ Giao diện đồ họa (GUI) - Khuyên dùng:**
```bash
python ransomware_gui.py
```

**Chế độ Dòng lệnh (CLI):**
```bash
# Quét thư mục thời gian thực (Bỏ qua training)
python ransomware_entropy_detector.py --scan-dir "C:/Users/data" --skip-train
```

### 4. Huấn luyện lại Mô hình AI
Hệ thống sử dụng mô hình học máy để phân loại các họ mã hóa. Nếu bạn muốn tự thu thập thêm dữ liệu và train lại model Random Forest:
```bash
python train_crypto_family_model.py
```
Quá trình này sẽ tự động sinh/bổ sung dataset đặc trưng giả lập mã độc và lưu trữ mô hình mới nhất vào thư mục `data/`.

---

## 🔬 Các loại Mã hóa được Hỗ trợ Nhận diện

Thuật toán kết hợp cả ML và Heuristics để đưa ra dự đoán về loại mã hóa bị nhiễm:

| Loại Mã hóa | Đặc điểm nhận diện trong lõi hệ thống | Ransomware điển hình |
| --- | --- | --- |
| **AES-CBC/ECB** | Entropy cao, phân phối block có tính lặp (ECB), hoặc có IV 16-byte ở đầu. | WannaCry, LockBit |
| **ChaCha20 / RC4** | Uniformity hoàn hảo, RC4 bias tại byte 0, hoặc nonce 12-byte (ChaCha). | REvil, BlackCat |
| **RSA (Asymmetric)**| Kích thước file đặc trưng, DER Header (30 82 / 30 81). | Thường dùng mã hóa khóa |
| **XOR / Yếu** | Điểm Index of Coincidence (IC) cao, phân phối lệch. | Các mã độc nghiệp dư |
| **Hybrid** | Mã hóa lai ghép (VD: RSA bọc khóa AES ở header, body là AES). | Đại đa số mã độc hiện đại |

---

## ⚠️ Tuyên bố miễn trách nhiệm

> Dự án này được thực hiện **hoàn toàn vì mục đích học thuật và nghiên cứu phòng thủ** trong môi trường lab cô lập tại Học viện Công nghệ Bưu chính Viễn thông (PTIT). Thuật toán nhằm mô phỏng hệ thống phát hiện hành vi mã độc. Nghiên cứu tuân thủ các quy định về đạo đức nghiên cứu an toàn thông tin.

---

## 📄 Giấy phép & Tác giả

- **Giấy phép:** MIT License
- **Tác giả:** Lưu Tuấn Minh - Khoa An toàn Thông tin – Học viện Công nghệ Bưu chính Viễn thông (PTIT)
