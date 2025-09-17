# PaddlePaddle-OCR pipeline using TRT and Triton
This is a TensorRT opitimized version of PaddlePaddleOCR pipeline running on triton inference server. It's partially borrowed from https://github.com/hungcao0402/OCR_Triton_Paddle/tree/main.

## OCR Pipeline Progress

| Task                  | Status   |
|-----------------------|----------|
| Document Orientation  | ✘        |
| Text-Detection        | ✔        |
| Textline Orientation  | ✘ (✔ Workaround)|
| Image Unwarping       | ✘        |
| Text Recognition      | ✔        |

### Custom adaptions
1. For Textline Orientation I found a workaround thats working better on my data. Every textcrop is aditionally predicted rotated by 180 degrees. I'll keep the one with higher confidence.
2. I calculate Textline angles during preprocessing and return them as output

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

After successfully building engines you can launch the server with `docker compose up`

## Usage

## Configuration

## TODOS:
- integrate doc ori module
- integrate texline ori module
- integrate image warping module (UVDoc)
