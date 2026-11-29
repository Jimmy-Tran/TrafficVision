# TrafficVision

TrafficVision is a Python-based vehicle detection, multi-object tracking, and line-crossing counter built with **YOLOv8**, **OpenCV**, **VidGear**, and **Supervision**.

The application reads a video stream, detects vehicles with a trained YOLO model, tracks detections across frames, and displays bounding boxes, tracking IDs, and motion traces. The user can define a virtual counting line by clicking two points in the video window; the application then counts tracked vehicles crossing that line.

## Features

- Vehicle detection using a trained Ultralytics YOLO model
- Multi-object tracking using a ByteTrack-based tracker
- Bounding-box, track-ID, and trajectory visualization
- Interactive virtual counting line defined with two mouse clicks
- Vehicle line-crossing count
- Video stream input through VidGear
- YOLO model training using the dataset configuration in `dataset/data.yaml`

## Tech stack

- Python
- Ultralytics YOLOv8
- OpenCV
- Supervision
- VidGear / CamGear
- ByteTrack tracker integration
- PyTorch and Torchvision

## Project structure

```text
TrafficVision/
├── dataset/
│   ├── data.yaml
│   ├── train/
│   ├── valid/
│   ├── test-image.jpg
│   └── test-video.mp4
├── src/
│   ├── car_tracking.py
│   ├── custom_bytetrack.yaml
│   ├── main.py
│   └── train.py
├── requirements.txt
├── test_gpu.py
└── test_resnet.py
```

> **Tracker module requirement:** `src/car_tracking.py` imports `ByteTrackTracker` from `trackers`. A `trackers` module is not currently included in the tracked repository files. Add your local `trackers.py` (or corresponding package) to the project and ensure it is importable before running the application. This is project-specific code, not a package installed by pip.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Jimmy-Tran/TrafficVision.git
cd TrafficVision
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch wheels can vary by operating system and hardware. If you need a specific CUDA-enabled build, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

### Optional: AMD GPU acceleration with DirectML

The repository includes DirectML checks in `test_gpu.py` and `test_resnet.py`. DirectML is optional; CPU execution does not require it. On supported Windows systems, install `torch-directml` separately and follow Microsoft's [PyTorch with DirectML setup guide](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-pytorch-windows). Check the supported PyTorch/Python versions before combining it with the versions installed by `requirements.txt`.

## Train the YOLO model

The training script initializes a pretrained `yolov8n.pt` model and uses `dataset/data.yaml`:

```bash
python src/train.py
```

Current settings in `src/train.py`:

- Epochs: `30`
- Image size: `640`
- Batch size: `4`
- Device: `cpu`
- Early stopping patience: `10`

Training output is written under the `outputs` project directory. After training, locate the generated `best.pt` checkpoint.

## Configure and run vehicle tracking

1. Make sure the `trackers` module is available, as described above.
2. Set `MODEL_PATH` in `src/main.py` to the trained `best.pt` checkpoint. The current script expects `runs/detect/outputs/trafficvision_ai-5/weights/best.pt`; this may need to be changed to match your actual training output directory.
3. Set `livestream_url` in `src/main.py` to the video or livestream URL you want to process.
4. From the repository root, run:

```bash
python src/main.py
```

5. In the video window, left-click two points to create the virtual counting line.
6. Press `q` to stop the application.

The application annotates detections with bounding boxes, tracker IDs, and trajectory traces. Once the line is created, the displayed vehicle total updates as tracked vehicles cross it.

## GPU checks

The repository includes two small scripts to test PyTorch and DirectML:

```bash
python test_gpu.py
python test_resnet.py
```

These tests require `torch`, `torchvision`, and (for DirectML device access) `torch-directml`. CUDA and DirectML are separate backends; an AMD GPU does not use CUDA.

## Troubleshooting

- **Missing model weights:** Train the model or provide a compatible YOLO checkpoint, then update `MODEL_PATH` in `src/main.py`.
- **`ModuleNotFoundError: trackers`:** Add the project's local `trackers` module to the repository/Python path. It is not supplied by this requirements file.
- **Livestream cannot be opened:** Check that the URL is reachable and supported by VidGear. Online video providers can change their streaming behavior; update `yt-dlp` when necessary. Some sources may also require external tools such as FFmpeg.
- **Slow inference:** `src/car_tracking.py` uses `imgsz=1280`. Lowering the inference image size or using a smaller model can improve speed, with a possible reduction in detection detail.
- **Dataset path errors:** `dataset/data.yaml` uses relative paths for training and validation images. Confirm that its folder names match the local dataset layout.

## Dataset

The dataset configuration defines one class, `vehicle`, and references training and validation image directories. Check the dataset's original source and license before redistributing it.

## License

No license file is currently present in the repository. Add a license if you want to specify the terms under which others may use or distribute the project.
