import os 
import numpy as np
import cv2
from functools import partial
import triton_python_backend_utils as pb_utils


def predict(x, model_name="OCRv5_det"):
    assert model_name in ['OCRv5_det', 'OCRv5_rec'], f'Mode {model_name} not supported'
    inputs = [pb_utils.Tensor("x", x)]
    outputs = ["fetch_name_0"]
    output = pb_utils.InferenceRequest(model_name=model_name,
                                       requested_output_names=outputs,
                                       inputs=inputs,
                                       preferred_memory=pb_utils.PreferredMemory(pb_utils.TRITONSERVER_MEMORY_CPU))
    response = output.exec()
    if response.has_error():
        raise pb_utils.TritonModelException(response.error().message())
    output = pb_utils.get_output_tensor_by_name(response, outputs[0]).as_numpy()
    return output

def calc_angles(dt_boxes):
    cv2.boxPoints()
    d10 = np.linalg.norm(dt_boxes[:,1] - dt_boxes[:,0], axis=1)
    d12 = np.linalg.norm(dt_boxes[:,2] - dt_boxes[:,1], axis=1)
    use_vertical = d12 > d10
    v = np.where(use_vertical[:,None],
                 dt_boxes[:,2] - dt_boxes[:,1],
                 dt_boxes[:,1] - dt_boxes[:,0])
    angle_rad = np.arctan2(v[:,1], v[:,0])
    angle_deg = np.degrees(angle_rad)
    angle_deg = (angle_deg + 180) % 180
    angle_deg[angle_deg > 90] -= 180
    return angle_deg

def calc_text_angle(bbox):
    # bbox hat die Form [x1, y1, x2, y2, x3, y3, x4, y4]
    x1, y1, x2, y2, x3, y3, x4, y4 = bbox
    
    # Verwende die obere Kante der Bounding Box (z. B. zwischen Punkt 1 und Punkt 2)
    delta_x = x2 - x1
    delta_y = y2 - y1
    
    # Berechne den Winkel in Radiant mit arctan2
    winkel_rad = np.arctan2(delta_y, delta_x)
    
    # Konvertiere den Winkel in Grad
    winkel_grad = np.degrees(winkel_rad)
    
    # Normalisiere den Winkel auf [0, 180°], da Text oft in Leserichtung oder um 180° gedreht ist
    winkel_grad = winkel_grad % 180
    
    return winkel_grad

class TritonPythonModel:
    def initialize(self, args):
        from det_preprocess import Preprocessor as DetPre
        from det_postprocess import Postprocessor as DetPost
        from rec_preprocess import Preprocessor as RecPre
        from rec_postprocess import Postprocessor as RecPost
        self.det_preprocessing = DetPre()
        self.det_model = partial(predict, model_name='OCRv5_det')
        self.det_postprocessing = DetPost()
        self.rec_preprocessing = RecPre()
        self.rec_model = partial(predict, model_name='OCRv5_rec')
        dir_name = os.path.dirname(os.path.realpath(__file__)) 
        dict_path = os.path.join(dir_name, 'v5.txt')
        self.rec_postprocessing = RecPost(dict_path)

    def execute(self, requests):

        responses = []

        for request in requests:

            input_image = pb_utils.get_input_tensor_by_name(request, "image").as_numpy()
            batch = input_image #[0]  # Batch=1
            
            ####################################
            ######### PPOCR Pipeline ###########
            ####################################

            ### TODO: Document Orientation
            ### TODO: Textline Orientation
            ### TODO: Image Unwarping
            
            resize_imgs, im_infos = self.det_preprocessing(batch)
            det_output = self.det_model(resize_imgs)
            dt_boxes = self.det_postprocessing(det_output, im_infos)
            
            if len(dt_boxes):
                list_crop_img = self.rec_preprocessing(batch[0], dt_boxes)
                rec_output = self.rec_model(list_crop_img)
                rec_texts, rec_scores = self.rec_postprocessing(rec_output)
            else:
                rec_texts = []
                rec_scores = []
            

            text = np.array(rec_texts, dtype=np.object_)
            box = np.array(dt_boxes, dtype='float32')
            score = np.array(rec_scores, dtype='float32')
            mask = score>=0.5
            out_tensors = [
                pb_utils.Tensor("text", text[mask]),
                pb_utils.Tensor("box", box[mask]),
                pb_utils.Tensor("angle", text_angle(box[mask])),
                pb_utils.Tensor("score", score[mask])
            ]
            responses.append(pb_utils.InferenceResponse(output_tensors=out_tensors))

        return responses