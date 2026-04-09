# Handwritten Script OCR (Telugu) with PaddleOCR

This project provides a simple inference script for transcribing Telugu text from manuscript images.

## 1) Install dependencies

If you already created a virtual environment, activate it first:

```powershell
.\venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

Then install PaddlePaddle (required backend):

```powershell
# CPU
pip install paddlepaddle

# OR GPU (pick the build matching your CUDA version)
pip install paddlepaddle-gpu
```

For Windows + Paddle GPU runtime (same setup that existed in Emerge2), install these runtime wheels too:

```powershell
pip install nvidia-cudnn-cu11==8.9.5.29 nvidia-cublas-cu11==11.11.3.6 nvidia-cuda-nvrtc-cu11==11.8.89
```

## 2) Run inference

```powershell
python inference_telugu_ocr.py path\\to\\manuscript.jpg --output transcription.txt
```

The script uses GPU by default and falls back to CPU automatically if GPU inference is unavailable.

If you want to fail when GPU is not available (no CPU fallback):

```powershell
python inference_telugu_ocr.py path\\to\\manuscript.jpg --output transcription.txt --strict-gpu
```

If you want CPU-only:

```powershell
python inference_telugu_ocr.py path\\to\\manuscript.jpg --output transcription.txt --cpu
```

For a single handwritten line image, use recognition-only mode (usually cleaner output):

```powershell
python inference_telugu_ocr.py path\\to\\line_image.jpg --output transcription.txt --single-line
```

Optional: skip model host connectivity checks at startup:

```powershell
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = "True"
```

## Notes

- Telugu OCR is enabled via `lang="te"`.
- Supports `.jpg`, `.jpeg`, and `.png` inputs.
- Output is printed to terminal and optionally saved as text.
- Use `--strict-gpu` to enforce GPU-only execution.

## Windows GPU troubleshooting

If you get this error:

`The third-party dynamic library (cudnn64_8.dll) ... is not configured correctly`

it means cuDNN is missing from your CUDA runtime path.

What I verified in your environment:

- GPU is detected (`nvidia-smi` works).
- `paddle.device.get_device()` reports `gpu:0`.
- CUDA Toolkit folder exists at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1`.
- No `cudnn64_8.dll` was found in that CUDA `bin` folder.

Fix steps:

1. Install a CUDA + cuDNN combination compatible with `paddlepaddle-gpu==2.6.2` (cuDNN 8 is required).
2. Ensure the folder containing `cudnn64_8.dll` is on Windows `PATH`.
3. Restart PowerShell and rerun OCR command.

To verify DLL visibility after setup:

```powershell
Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\cudnn64_8.dll"
```
