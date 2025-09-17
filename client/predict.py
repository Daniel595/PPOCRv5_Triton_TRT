import numpy as np 
import glob, os
import cv2
from triton_client import TritonClient

client = TritonClient('localhost:8001', 'det-rec-ensemble', shm=False)


crops = ['img_12.jpg']
# crops = glob.glob('ocr_crops/*.png')

for crop in sorted(crops):
    img = cv2.imread(crop)
    print(crop, img.shape)
    # try:
    result = client.triton_predict(0, [img[None]])
    # batch = np.stack((img, img), 0)
    # result = client.triton_predict(0, [batch])
    print(result)
    for txt, conf in zip(result['rec_text'], result['rec_score']):
        text = txt.decode("utf-8")
        # if text.startswith('N') and len(text) == 10:
        print(f'text: {text} ({conf:.2f})')
    # except:
    #     pass
