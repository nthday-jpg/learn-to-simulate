# `_reference/` — bản gốc để đối chiếu

Thư mục này chứa code cũ, **không được import** và không nằm trong package
`learn_to_simulate`. Mục đích là để tra cứu khi bạn tự viết lại phần graph.

| File | Nội dung | Dùng khi nào |
|---|---|---|
| `graph_network.py` | `GraphsTuple` cũ, `build_mlp`, `MLPWithLayerNorm`, `InteractionNetwork`, `EncodeProcessDecode` | Viết `model/network.py` |
| `connectivity_utils.py` | KD-tree radius connectivity, xử lý batch/offset | Viết `data/graph_builder.py` |
| `learned_simulator.py` | Bản đầy đủ: encoder preprocessor + decoder + target acceleration | So sánh với `model/simulator.py` đã tách |
| `train.py` | Train/eval/rollout + checkpoint | Viết lại training loop |
| `demo.py` | Demo dữ liệu giả, chạy được toàn pipeline | Chạy thử nhanh |
| `run.sh` | Script end-to-end cũ (đã biết là hỏng ở bước `scripts/demo.py`) | Tham khảo CLI |
| `notebooks/inspect_dataset.ipynb` | Đọc và xem TFRecord | Kiểm tra dữ liệu |
| `images/water_ramps_rollout.gif` | Kết quả rollout mẫu | — |

## Vì sao import trong đây bị hỏng?

Các file dùng import tương đối của package cũ (`from ..data import ...`) nên
không chạy được khi đặt ngoài `src/`. Nếu cần chạy lại bản cũ, lấy từ git:

```bash
git log --oneline -- src/learn_to_simulate/model/graph_network.py
git show <commit>:src/learn_to_simulate/model/graph_network.py
```

Hoặc tạm copy file vào đúng vị trí cũ rồi sửa import.

## Thứ tự đọc đề xuất

1. `connectivity_utils.py` — chỉ ~60 dòng cốt lõi, hiểu senders/receivers.
2. `graph_network.py` mục `InteractionNetwork` — hiểu message passing.
3. `learned_simulator.py` mục `_encoder_preprocessor` — hiểu feature engineering.
4. `train.py` mục `get_predicted_and_target_normalized_accelerations` — hiểu target/noise.
