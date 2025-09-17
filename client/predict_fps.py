import time
import cv2
from triton_client import TritonClient

client = TritonClient('localhost:8001', 'PPOCR_pipeline', shm=True)

crops = ['img_12.jpg']
img = cv2.imread(crops[0])
# img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
# img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
# img = cv2.rotate(img, cv2.ROTATE_180)
N_ITER = 100

t0 = time.time()
for k in range(N_ITER):
    client.triton_enqueue(k, [img[None]])

for k in range(N_ITER):
    idx, result, _ = client.out_q.get()
    print(result)

t1 = time.time()

diff = t1-t0

print(f'FPS: {N_ITER/diff:.3f}')

