import cv2
import numpy as np

class PreProcessor:
    def __init__(self,
                 resize_short=256,
                 crop_size=224,
                 mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225),
                 scale=0.00392156862745098):
        self.resize_short = resize_short
        self.crop_size = crop_size
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.scale = scale

    def resize_shorter_side(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if h < w:
            new_h = self.resize_short
            new_w = int(w * (new_h / h))
        else:
            new_w = self.resize_short
            new_h = int(h * (new_w / w))
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    def center_crop(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        ch, cw = self.crop_size, self.crop_size
        start_h = (h - ch) // 2
        start_w = (w - cw) // 2
        return img[start_h:start_h+ch, start_w:start_w+cw]

    def normalize(self, img: np.ndarray) -> np.ndarray:
        img = img.astype(np.float32) * self.scale
        img = (img - self.mean) / self.std
        return img

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """
        Args:
            img (np.ndarray): Input image (H,W,3) BGR oder RGB
        Returns:
            np.ndarray: Normalisiertes Bild (C,H,W)
        """
        img = self.resize_shorter_side(img)
        img = self.center_crop(img)
        img = self.normalize(img)

        # (H,W,C) -> (C,H,W)
        img = np.transpose(img, (2, 0, 1))
        return img[None]
