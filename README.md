# Learning to Simulate Complex Physics with Graph Networks

PyTorch scaffold dựa trên bài báo ICML 2020
[Learning to Simulate Complex Physics with Graph Networks](https://arxiv.org/abs/2002.09405)
(Sanchez-Gonzalez et al.).

Repo này **không phải bản port hoàn chỉnh** nữa. Nó được thu gọn thành phần
hạ tầng (đọc dữ liệu, biểu diễn graph, decoder vật lý, render) để bạn tự viết
lại hai phần cốt lõi của một Graph Neural Network:

| Phần cần viết | File | Nhiệm vụ |
|---|---|---|
| Graph builder | `src/learn_to_simulate/data/graph_builder.py` | positions → `GraphsTuple` (connectivity + node/edge features) |
| Graph network | `src/learn_to_simulate/model/network.py` | `GraphsTuple` → normalized acceleration (encode/process/decode) |

Bản implementation gốc, đầy đủ và đã chạy được nằm trong
[`_reference/`](_reference/README.md) để đối chiếu.

## Kiến trúc

```
positions [N, T, dim]
      │
      ▼  data/graph_builder.py          ← BẠN VIẾT
  GraphsTuple (nodes, edges, senders, receivers, globals, n_node, n_edge)
      │
      ▼  model/network.py               ← BẠN VIẾT
normalized acceleration [N, dim]
      │
      ▼  model/simulator.py             ← đã có (không học)
next position [N, dim]
```

`model/simulator.py` chỉ làm 3 việc cố định: giải chuẩn hoá gia tốc, tích phân
Euler (`dt = 1`), và tính target acceleration khi training (có xử lý noise).

## Cấu trúc repo

```
src/learn_to_simulate/
  graphs.py                  GraphsTuple + segment_sum + broadcast globals
  utils.py                   Stats, time_diff
  data/
    reading_utils.py         TFRecord + protobuf decoder (không cần TensorFlow)
    dataset.py               OneStepDataset, RolloutDataset, collate
    graph_builder.py         TODO — connectivity + features
  model/
    network.py               TODO — EncodeProcessDecode
    simulator.py             decoder Euler + target acceleration
    noise_utils.py           random-walk noise
  visualization/
    render_rollout.py        render rollout pickle ra GIF/mp4
  training/
    device_utils.py          auto chọn CUDA/ROCm/CPU
_reference/                  code gốc để tra cứu (không được import)
scripts/download_dataset.sh  tải dataset
datasets/                    dữ liệu (đã gitignore)
```

## Setup

```bash
uv sync --extra pytorch
```

`torch` không ghim index nên mặc định là bản CUDA trên Linux. Với CPU-only hoặc
ROCm, cài lại torch từ index tương ứng rồi dùng `uv run --no-sync` (tránh
`uv run` re-sync và cài đè torch).

## Dữ liệu

```bash
bash ./scripts/download_dataset.sh WaterDrop /tmp/datasets
```

Mỗi dataset gồm `metadata.json` + `train/valid/test.tfrecord`. Metadata chứa
`dim`, `sequence_length`, `default_connectivity_radius`, `bounds`,
`vel_mean/std`, `acc_mean/std` — chính là các tham số bạn cần cho encoder.

Kiểm tra nhanh dữ liệu mà không cần TensorFlow:

```python
from learn_to_simulate.data import TFRecordDataset, parse_serialized_simulation_example, read_metadata

meta = read_metadata("/tmp/datasets/WaterDrop")
record = TFRecordDataset("/tmp/datasets/WaterDrop/valid.tfrecord")[0]
context, features = parse_serialized_simulation_example(record, meta)
print(features["position"].shape)      # (sequence_length + 1, N, dim)
print(context["particle_type"].shape)  # (N,)
```

`OneStepDataset` nhận độ dài chuỗi đầu vào khi khởi tạo (không còn hằng số
toàn cục):

```python
from learn_to_simulate import OneStepDataset, read_metadata

meta = read_metadata("/tmp/datasets/WaterDrop")
dataset = OneStepDataset("/tmp/datasets/WaterDrop", "train", meta,
                         input_sequence_length=6)
```

Với `input_sequence_length=6`, mỗi mẫu có `position` dạng `[N, 6, dim]` và
`target_position` dạng `[N, dim]`.

Theo mặc định, `OneStepDataset` decode **một lần** toàn bộ split vào RAM trong
`__init__` (`decode_once=True`), nên `__getitem__` chỉ còn là một NumPy slice.
Với WaterDrop, train split chiếm khoảng ~4.5 GB RAM và decode mất ~20 giây; các
DataLoader worker dùng `fork` sẽ chia sẻ mảng qua copy-on-write. Nếu split
không vừa RAM, truyền `decode_once=False` để quay lại đọc TFRecord lazy.

## Lộ trình học

1. **Đọc `graphs.py`** — hiểu vì sao batch là disjoint union và `segment_sum`
   chính là scatter-add.
2. **Viết `build_graph`** — bắt đầu bằng vòng lặp O(N²) cho dễ hiểu, sau đó
   thay bằng `scipy.spatial.cKDTree`. Kiểm tra: số edge mỗi node, self-edge,
   offset giữa các graph trong batch.
3. **Viết `EncodeProcessDecode`** — MLP encoder, N lớp interaction network có
   residual, MLP decoder. In shape ở từng bước.
4. **Ghép thành training loop** — xem `_reference/train.py` để biết target
   acceleration và mask kinematic được tính thế nào.
5. **Rollout + render** — dùng `_reference/train.py::rollout` và
   `visualization/render_rollout.py`.

## Ghi chú quan trọng khi tự viết

- Batch là nhiều graph ghép lại: **phải cộng offset** vào `senders/receivers`.
- Self-edge được giữ (`add_self_edges=True`) theo đúng paper.
- Globals chỉ đi vào encoder, không truyền qua các lớp message passing.
- Target acceleration dùng **nghịch đảo Euler trên chuỗi vị trí đã thêm noise**,
  không phải sai phân bậc hai trực tiếp.
- Hạt kinematic (id = 3) phải được mask ở loss, noise và khi rollout.

## Citation

    @inproceedings{sanchezgonzalez2020learning,
      title={Learning to Simulate Complex Physics with Graph Networks},
      author={Alvaro Sanchez-Gonzalez and Jonathan Godwin and Tobias Pfaff and
              Rex Ying and Jure Leskovec and Peter W. Battaglia},
      booktitle={International Conference on Machine Learning},
      year={2020}
    }
