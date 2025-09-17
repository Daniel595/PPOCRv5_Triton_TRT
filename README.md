# Tritonserver OCR TRT

In this fork I'm running the models from the PPOCRv5 pipeline as tensorrt optimized models.

## OCR Pipeline Progress
The basic pipeline is working but the optional modules aren't yet.

| Task                  | Status   |
|-----------------------|----------|
| Document Orientation  | ✘ |
| Text-Detection        | ✔ |
| Textline Orientation  | ✘ |
| Image Unwarping       | ✘ |
| Text Recognition      | ✔ |

## Setup

```bash
git clone git@github.com:Daniel595/OCR_Triton_Paddle_TRT.git
cd OCR_Triton_Paddle_TRT
make setup_model_repo
```
The make command `setup_model_repo` tries to:
1. download the required models 
2. export to onnx 
3. copy them to the triton model repository 
4. build the trt engines

After successfully building engines you can launch the server with `docker compose up tritonserver`

## Usage

## Configuration

## TODOS:
- integrate doc ori module
- integrate texline ori module
- integrate image warping module (UVDoc)
