import time 
import weakref
import logging
import queue
import threading
import numpy as np
from functools import partial
import logging
try:
    import tritonclient.utils.shared_memory as triton_shm
except:
    print('Cannot import triton-shm')
    triton_shm = None
from tritonclient.utils import triton_to_np_dtype
from tritonclient.utils import InferenceServerException
import tritonclient.grpc as grpcclient

logging.basicConfig(level=logging.INFO)


def force_free_shm(url, shm_prefix='/dev/shm/triton_buffer_*', worker_name=None):
    import os, glob
    client = grpcclient.InferenceServerClient(url)
    client.unregister_system_shared_memory()
    buffers = glob.glob(shm_prefix)
    for buffer in buffers:
        if worker_name is not None:
            # only free shm of provided worker name
            if worker_name in buffer:
                os.remove(buffer)
            else:
                continue
        else:
            # free all shms -> only one worker
            os.remove(buffer)
    
class TritonClient:
    
    def __init__(self, url, model_name, model_version='', shm=True, worker_name='worker_1', logger=None):
        weakref.finalize(self, self.close)
        self.logger = logger
        if logger is None:
            self.logger = logging
        self.url = url
        self.model_name = model_name
        self.worker_name = worker_name
        self.client:grpcclient.InferenceServerClient = None
        self.shm_handles = dict()
        self._init(url, model_name, model_version, shm, worker_name)
    
    def close(self):
        self._free_shm(self.shm_handles)
        if self.client is not None:
            self.client.close()
            self.initialized = False
            self.client = None
            self.url = None
    
    def clear(self):
        self.logger.info(f'TritonClient: clear')
        # finish all predictions
        self.flush()
        # clear out queue
        self.out_q.queue.clear()
        # free shared memory
        self._free_shm(self.shm_handles)
        self.logger.info(f'TritonClient: clear finished')
    
    ############# INIT #############
    
    def _init(self, url, model_name, model_version, shm, worker_name):
        # init locals
        self._init_daemon()
        # connect
        self.worker_name = worker_name
        self.client = grpcclient.InferenceServerClient(url=url)
        self.url = url
        self.model_repo = self._read_model_repo()
        self.initialized = self.set_model(model_name, model_version)
        # cleanup and validate shm
        force_free_shm(url, worker_name=self.worker_name)
        self.shm = shm
        self.shm_handles = dict()
        if shm:
            if triton_shm is None:
                self.logger.warning('Could not import triton_shm! Setting shm to False')
                self.shm = False
    
    def _init_daemon(self):
        self.num_requests = 0
        self.num_responses = 0
        self.flushing = False
        self.ready_event = threading.Event()
        self.callback = None
        self.out_q = queue.Queue()

    def _read_model_repo(self):
        models = dict()
        repo = self.client.get_model_repository_index()
        for m in repo.models:
            name, version, state = m.name, m.version, m.state
            if state != "READY":
                self.logger.warning(f"Model {name} was found in model repository but is not ready. Skipping metadata and config extraction. This behaviour is OK if model will not be used.")
                models[name] = {'version': version, 'state': state, 
                            'metadata': None, 'config': None}
                continue
            try:
                metadata = self.client.get_model_metadata(name, version)
                config = self.client.get_model_config(name, version)
                models[name] = {'version': version, 'state': state, 
                                'metadata': metadata, 'config': config}
            except InferenceServerException as e:
                self.logger.warning(f"Reading model repo failed for model {name}: {e}")
                raise e
        return models
        
    ############# INFERENCE #############

    def triton_stream(self, q_size=3):
        def _enqueue_handler(idx, inputs, **bypass):
            in_prediction = self.num_requests - self.num_responses
            if in_prediction < q_size:
                self.triton_enqueue(idx, inputs, **bypass)
        return _enqueue_handler

    def triton_enqueue(self, idx, inputs, **bypass):
        """Enqueues images and additional info into a selected pipeline.

        Args: 
            idx (int): The idx for the image(s) that will be processed\n
            img (dict, list): inputs as\n
            kwargs (dict): additional info to bypass\n

        Returns:
            None
        """
        assert not self.flushing, 'Prediction while flushing is not possible'
        handles = self.assign_input_tensors(inputs)
        try:
            self.client.async_infer(model_name=self.model_name,
                                callback=partial(self._completion_callback, 
                                                    idx, handles, bypass),
                                request_id=str(idx),
                                inputs=self.input_tensors, 
                                outputs=self.output_tensors)
            self.num_requests += 1
        except InferenceServerException as e:
            self._free_shm(handles)
            self.logger.warning(f"Inference request failed for {idx}: {e}")
            raise e
    
    def triton_predict(self, idx, inputs, **kwargs):
        """predict inputs

        Args:
            idx (int): inted
            inputs (list, dict): inputs as dict or list
            kwargs (dict): additional info to bypass\n

        Returns:
            dict: triton outputs as dict
        """
        assert not self.flushing, 'Prediction while flushing is not possible'
        handles = self.assign_input_tensors(inputs)
        res = self.client.infer(model_name=self.model_name,
                                request_id=str(idx),
                                inputs=self.input_tensors, 
                                outputs=self.output_tensors)
        self._free_shm(handles)
        outputs = dict()
        for output in res._result.outputs:
            outputs[output.name] = res.as_numpy(output.name)
        return outputs
    
    def flush(self):
        """Flushes pipeline when no images are left to be processed. Waits until all infer responses are queued in 
        self.out_q. Enqueues a response with idx == -1. Then inits self.num_requests and self.num_responses and returns.

        Returns:
            None
        """
        self.flushing = True
        self.logger.info(f"Waiting for {self.num_requests - self.num_responses} to terminate...")
        if (self.num_requests == 0 or (self.num_requests - self.num_responses == 0)): 
            self.ready_event.set()
        self.ready_event.wait()
        self.logger.info("All requests completed.")
        self._init_daemon() # prepare daemon for next prediction
        self._free_shm(self.shm_handles)

    def set_callback(self, callback):
        self.callback = callback

    def _completion_callback(self, idx, shm_handles, bypass, result, error):
                            #  result:grpcclient.InferResult, 
                            #  error:InferenceServerException):
        """Callback function which is executed by the server when an inference was processed.
        
        Args:
            idx (int): The idx for the image(s) that will be processed\n
            shm_ip_handle #TODO
            input_data_shm #TODO
            bypass (dict): bypassed data
            result (InferResult): InferResult Object which holds the inference results from the pipeline\n
            error: None if infer was OK. Holds the error msg produced by the triton server\n

        Returns:
            None
        """
        self.num_responses += 1
        self._free_shm(shm_handles)
        outputs = {'error': None}
        if error is not None:
            self.logger.error(f'{error}')
            outputs['error'] = error.message()
        if result is not None:
            for output in result._result.outputs:
                outputs[output.name] = result.as_numpy(output.name)
        if self.callback is None:
            self.out_q.put((idx, outputs, bypass))
        else:
            self.callback(idx, outputs, bypass)
        if (self._all_requests_completed()):
            self.ready_event.set()
            
        
    ############# MODEL HANDLING #############
    
    def set_model(self, model_name, model_version):
        """Sets the input model for the TritonDaemon. Checks if model is loaded and then sets the input configurations. 
        If the model is not loaded then it will call the load_model() function with the specified name.

        Args:
            model_name (str): The name of the model to be set

        Returns:
            None
        """
        if self.client is None:
            return False
        if model_name is None:
            return False
        if not self.client.is_model_ready(model_name):
            self.logger.info(f"Model '{model_name}' is not loaded yet. Calling load_model() to load '{model_name}'")
            self.load_model(model_name, model_version)
        self.logger.info(f"Set model: '{model_name}'")
        self.metadata = self.client.get_model_metadata(model_name)
        self.config = self.client.get_model_config(model_name)
        self.validate_model_version(model_name, model_version)
        self.model_name = model_name
        self.model_version = model_version
        self._make_tensors()
        return True
        
    def validate_model_version(self, model_name, model_version, raise_error=True):
        model_loaded = self.client.is_model_ready(model_name)
        correct_version = self.client.is_model_ready(model_name, model_version)
        self.model_repo = self._read_model_repo()
        if model_loaded and not correct_version:
            if raise_error:
                raise Exception(ValueError(f'Model version mismatch: requested: {model_version} got: {self.model_repo[model_name]}'))
            else:
                self.logger.warning(f'Model version mismatch: requested: {model_version} got: {self.model_repo[model_name]}')
            return False
        return True
        
    def load_model(self, model_name, model_version):
        """Tries to load the specified model on the server.

        Args:
            model_name (str): The model_name of the model.
        
        Returns:
            None
        """
        self.client.load_model(model_name)
        self.validate_model_version(model_name, model_version, raise_error=True)
        self.logger.info(f"Successfully loaded model '{model_name}'")
        
    def unload_model(self, model_name, model_version):
        """Tries to unload the specified model from the server.

        Args:
            model_name (str): The model_name of the model.
        
        Returns:
            None
        """
        self.validate_model_version(model_name, model_version, raise_error=False)
        self.client.unload_model(model_name)
        self.model_repo = self._read_model_repo()
        self.logger.info(f"Successfully unloaded model '{model_name}'")
        
    def reload_model(self, model_name, model_version):
        self.unload_model(model_name, model_version)
        self.load_model(model_name, model_version)

    def warmup(self, model_name, model_version="", min_batch_size=1, 
               max_batch_size=None, n_iter=10):
        if not self.client.is_model_ready(model_name, model_version):
            self.load_model(model_name)
        try:
            self.logger.info(f'Warmup Model {model_name}.')
            if max_batch_size is None:
                config = self.client.get_model_config(model_name)
                max_batch_size = config.config.max_batch_size
            metadata = self.model_repo[model_name]['metadata']
            # metadata = self.client.get_model_metadata(model_name)
            inp = metadata.inputs[0]
            outp = metadata.outputs[0]
            shape = inp.shape
            input_tensor = grpcclient.InferInput(inp.name, shape, inp.datatype)
            outp = grpcclient.InferRequestedOutput(outp.name)
            if shape[0] == -1:
                shape = inp.shape[1:]
            self.logger.info(f'Inferencing {model_name} with batchsize range from {min_batch_size} to {max_batch_size}')
            for batchsize in [max_batch_size, *list(range(min_batch_size, max_batch_size))]:
                batch_shape = [batchsize] + shape
                dummy_input = np.zeros(batch_shape, dtype=triton_to_np_dtype(inp.datatype))
                input_tensor.set_shape(batch_shape)
                input_tensor.set_data_from_numpy(dummy_input)
                self.logger.info(f'Inferencing input with shape {dummy_input.shape}')
                tic = time.time()
                for i in range(n_iter):
                    self.client.infer(model_name, 
                                      inputs=[input_tensor], 
                                      model_version=model_version, 
                                      outputs=[outp])
                toc = time.time()
                self.logger.info(f'Inferencing model {model_name} on batchsize {batchsize} for {n_iter} iterations took {toc-tic:.3f} ({(10*batchsize)/(toc-tic):.3f} FPS)')
            self.logger.info(f'Warmup for {model_name} successfull!')
        except Exception as e:
            self.logger.error(f"Got an Error during warmup: {e}")
            self.logger.error(f'Warmup for {model_name} failed!')
    
    
    
    ############# SET INPUT AND OUTPUT TENSORS #############
    
    def _make_tensors(self):
        """Sets the input and output tensors for the pipeline."""
        if not self.model_name: 
            self.logger.warning(f"No input model was provided for TritonDaemon. Call set_model(self, model_name). Can not set tensors.")
            return
        try:
            self.logger.info(f"Setting inputs")
            self._set_input_tensors()
            self.logger.info(f"Setting outputs")
            self._set_output_tensors()
        except Exception as e:
            self.logger.error(f"{e}")
            self.logger.warning(f"Setting self.model_name to None to prevent crashing")
            self.model_name = None
            self.input_tensors = []
            self.output_tensors = []
            raise e
    
    def _all_requests_completed(self):
        """Checks if all requests and their responses are fully processed and if the pipeline is flushed.
        
        Returns:
            boolean
        """
        return self.flushing and self.num_responses == self.num_requests

    def _set_input_tensors(self):
        """Sets the input for the triton pipeline with the specified parameters.

        Args:
            input_data (list):  A list of input data containing the (name, shape, dtype) of each input tensor.
            List has to be of len 2. The first element in the list always represents the image input metadata and 
            the second element in the list always represents the kwargs input metadata. 

        Returns:
            None
        """
        self.input_tensors = []
        try:
            for inp_tensor in self.metadata.inputs:
                self.input_tensors.append(grpcclient.InferInput(inp_tensor.name, inp_tensor.shape, inp_tensor.datatype))
                self.logger.info(f"Input-Name: {inp_tensor.name}, Input-Shape: {inp_tensor.shape}; Input-dtype: {inp_tensor.datatype}")
        except InferenceServerException as e:
            self.logger.error(f"Error while setting input tensors: {e}")
            raise e

    def _set_output_tensors(self):
        """Sets the output for the triton model pipeline. Creates a list of 'InferRequestedOutput' objects and appends it
        to 'self.output_tensors'.

        Args:
            output_data (list): A list of output data containing the (name, shape, dtype) of each output tensor.
        
        Returns:
            None
        """
        self.output_tensors = []
        try:
            for output in self.metadata.outputs:
                self.output_tensors.append(grpcclient.InferRequestedOutput(output.name))
                self.logger.info(f"Output-Name: {output.name}, Output-Shape: {output.shape}; Output-dtype: {output.datatype}")
        except InferenceServerException as e:
            self.logger.error(f"Error while setting output tensors: {e}")
            raise e
        
    
    ############# SHM/GRPC Management #############
    
    def assign_input_tensors(self, inputs):
        # TODO: check if we have shm space left. If not use grpc
        if self.shm:
            shm_handles = self._assign_shm_tensors(inputs)
        else:
            self._assign_grpc_tensors(inputs)
            shm_handles = None
        return shm_handles
    
    def _free_shm(self, shm_handles):
        """Destroys the shared memory region.

        Args:
            shm_ip_handle (int): The handle of the shared memory region to be destroyed
        """
        if isinstance(shm_handles, dict):
            for shm_name, shm_handle in shm_handles.copy().items():
                triton_shm.destroy_shared_memory_region(shm_handle)
                self.client.unregister_system_shared_memory(shm_name)
                del self.shm_handles[shm_name]
    
    def _assign_shm_tensors(self, inputs):
        def set_shm(i, inp):
            input_size = inp.size * inp.itemsize
            shm_name = f"triton_buffer_{self.num_requests}_{i}_{self.worker_name}"
            shm_key = f"/triton_input_shm_region_{self.num_requests}_{i}_{self.worker_name}"
            shm_handle = triton_shm.create_shared_memory_region(shm_name, shm_key, input_size)
            self.client.register_system_shared_memory(shm_name, shm_key, input_size)
            triton_shm.set_shared_memory_region(shm_handle, [inp])
            self.input_tensors[i].set_shape(inp.shape)
            self.input_tensors[i].set_shared_memory(shm_name, input_size)
            return shm_handle, shm_name
        shm_handles = dict()
        if isinstance(inputs, list):
            for i, inp in enumerate(inputs):
                shm_handle, shm_name = set_shm(i, inp)
                shm_handles[shm_name] = shm_handle
        elif isinstance(inputs, dict):
            for k, v in inputs.items():
                # for i, tensor in enumerate(self.metadata.inputs):
                for i, tensor in enumerate(self.input_tensors):
                    if tensor.name() == k:
                        shm_handle, shm_name = set_shm(i, v)
                        shm_handles[shm_name] = shm_handle
        self.shm_handles.update(shm_handles)
        return shm_handles
            
    def _assign_grpc_tensors(self, inputs):
        def _set_tensor(i, inp):
            self.input_tensors[i].set_shape(inp.shape)
            self.input_tensors[i].set_data_from_numpy(inp)
        if isinstance(inputs, list):
            for i, inp in enumerate(inputs):
                _set_tensor(i, inp)
        elif isinstance(inputs, dict):
            for k, v in inputs.items():
                for i, tensor in enumerate(self.input_tensors):
                    if tensor.name() == k:
                        _set_tensor(i, v)
