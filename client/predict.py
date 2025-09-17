import cv2
from triton_client import TritonClient

client = TritonClient('localhost:8001', 'PPOCR_pipeline', shm=True)
crops = ['img_12.jpg']
img = cv2.imread(crops[0])
img = cv2.imread(crops[0])
# img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
# img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
# img = cv2.rotate(img, cv2.ROTATE_180)
result = client.triton_predict(0, [img[None]])
print(result)

