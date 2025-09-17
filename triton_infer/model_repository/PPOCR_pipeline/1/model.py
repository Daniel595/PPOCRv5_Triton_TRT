import os 
import numpy as np
import cv2
from functools import partial
import triton_python_backend_utils as pb_utils


def predict(x, model_name="OCRv5_det"):
    assert model_name in ['OCRv5_det', 'OCRv5_rec', 'PP-LCNet_textline_ori', 'PP-LCNet_doc_ori'], f'Mode {model_name} not supported'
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

class TritonPythonModel:
    def initialize(self, args):
        from det_preprocess import Preprocessor as DetPre
        from det_postprocess import Postprocessor as DetPost
        from rec_preprocess import RecPreprocessor as RecPre
        from rec_postprocess import Postprocessor as RecPost
        from doc_ori_preprocess import PreProcessor as DocPre
        self.doc_pre = DocPre()
        self.det_preprocessing = DetPre()
        self.det_postprocessing = DetPost()
        self.rec_preprocessing = RecPre()
        dir_name = os.path.dirname(os.path.realpath(__file__)) 
        dict_path = os.path.join(dir_name, 'v5.txt')
        self.rec_postprocessing = RecPost(dict_path)
        
        self.det_model = partial(predict, model_name='OCRv5_det')
        self.rec_model = partial(predict, model_name='OCRv5_rec')
        self.doc_ori_model = partial(predict, model_name='PP-LCNet_doc_ori')
        self.textline_ori_model = partial(predict, model_name='PP-LCNet_textline_ori')
        self.unwarping_model = partial(predict, model_name='UVDoc')


    def execute(self, requests):

        responses = []

        for request in requests:

            input_image = pb_utils.get_input_tensor_by_name(request, "image").as_numpy()
            batch = input_image

            # use_doc_ori = pb_utils.get_input_tensor_by_name(request, "use_doc_orientation")
            # use_textline_ori = pb_utils.get_input_tensor_by_name(request, "use_textline_orientation")
            # if use_doc_ori is None:
            #     use_doc_ori = False
            # else:
            #     use_doc_ori = use_doc_ori.as_numpy()[0]
            # if use_textline_ori is None:
            #     use_textline_ori = False
            # else:
            #     use_textline_ori = use_textline_ori.as_numpy()[0]
            
            
            ####################################
            ######### PPOCR Pipeline ###########
            ####################################

            ### TODO: Document Orientation [1,8]x3x224x224
            ### TODO: Image Unwarping
            ### TODO: Textline Orientation [1,8]x3x80x160
            
            resize_imgs, im_infos = self.det_preprocessing(batch)
            det_output = self.det_model(resize_imgs)
            dt_boxes = self.det_postprocessing(det_output, im_infos)
            
            if len(dt_boxes):
                text_crops, angles = self.rec_preprocessing(batch[0], dt_boxes)
                rec_output = self.rec_model(text_crops)
                rec_texts, rec_scores, angles = self.rec_postprocessing(rec_output, angles)
            else:
                rec_texts = []
                rec_scores = []
                angles = []

            text = np.array(rec_texts, dtype=np.object_)
            box = np.array(dt_boxes, dtype='float32')
            score = np.array(rec_scores, dtype='float32')
            angles = np.array(angles, dtype='float32')
            angles[angles>180] -= 360
            mask = score >= 0.5
            out_tensors = [
                pb_utils.Tensor("text", text[mask]),
                pb_utils.Tensor("box", box[mask]),
                pb_utils.Tensor("angle", angles[mask]),
                pb_utils.Tensor("score", score[mask])
            ]
            responses.append(pb_utils.InferenceResponse(output_tensors=out_tensors))

        return responses