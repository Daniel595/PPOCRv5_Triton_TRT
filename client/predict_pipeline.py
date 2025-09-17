import threading
import numpy as np 
import glob, os
import cv2
from triton_client import TritonClient

client = TritonClient('localhost:8001', 'PPOCR_pipeline', shm=True)
# client = TritonClient('localhost:8001', 'det-rec-ensemble', shm=True)

import time

crops = ['img_12.jpg']
# crops = glob.glob('ocr_crops/*.png')
# crops = ['ocr_crops/img_9_crop_0.png']
crops = ['ocr_crops/img_75_crop_0.png']

img = cv2.imread(crops[0])
# img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
# img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
img = cv2.rotate(img, cv2.ROTATE_180)
cv2.imwrite('rot.png', img)
t0 = time.time()
for k in range(1):
    # print(crop, img.shape)
    client.triton_enqueue(k, [img[None]])
    # try:
    # result = client.triton_predict(0, [img[None]])
    # batch = np.stack((img, img), 0)
    # result = client.triton_predict(0, [batch])
    # print(result)
    # print(len(result['text']))
    # for txt, conf in zip(result['rec_text'], result['rec_score']):
    #     text = txt.decode("utf-8")
    #     # if text.startswith('N') and len(text) == 10:
    #     print(f'text: {text} ({conf:.2f})')
    # except:
    #     pass

for k in range(1):
    print(client.out_q.get())
    print(k)
t1 = time.time()

diff = t1-t0
print(1/diff)

