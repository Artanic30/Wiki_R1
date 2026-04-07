import ray
import threading
from collections import defaultdict
import numpy as np


def debug_point():
    import torch.distributed as dist
    if dist.is_initialized():  # 检查是否已初始化分布式
        if dist.get_rank() == 0:
            import ipdb;
            ipdb.set_trace()
        dist.barrier()
    else:
        import ipdb;
        ipdb.set_trace()  # 单机模式直接进入调试

@ray.remote
class SharedDict:
    def __init__(self, initial_dict=None):
        self.data = defaultdict(dict)
        self.lock = threading.Lock()
        if initial_dict:  # 如果提供了初始字典
            for key, value in initial_dict.items():
                self.data[key] = value
    def initialize_from_dict(self, source_dict):
        with self.lock:
            self.data.clear()
            for key, value in source_dict.items():
                self.data[key] = value

    def get(self, key):
        return self.data.get(key)

    def update(self, key, value):
        with self.lock:
            self.data[key] = value

    def get_all(self):
        return dict(self.data)



@ray.remote
class DifficultyEstimationState:
    def __init__(self, initial_correlation_dict=None, initial_acc_dict=None, initial_var_dict=None,
                 initial_data_acc_dict=None, initial_data_var_dict=None, dataid2entity=None, extra_info=None, observation=None):
        super().__init__()
        self.data = defaultdict(dict)
        self.data['K'] = initial_correlation_dict
        self.data['A'] = initial_acc_dict
        self.data['V'] = initial_var_dict
        self.data['data_A'] = initial_data_acc_dict
        self.data['data_V'] = initial_data_var_dict
        self.data['dataid2entity'] = dataid2entity
        self.data['extra_info'] = extra_info
        self.data['observation'] = observation

        self.lock = threading.Lock()

    def compute(self):
        pass

    def get(self, key):
        return self.data.get(key)

    def update(self, key, value):
        with self.lock:
            self.data[key] = value

    def get_all(self):
        return dict(self.data)



@ray.remote
class SampleState:
    def __init__(self, initial_correlation_dict=None, initial_acc_dict=None, initial_var_dict=None,
                 initial_data_acc_dict=None, initial_data_var_dict=None, dataid2entity=None, extra_info=None,
                 dataid2difficulty_level=None):
        super().__init__()
        self.data = defaultdict(dict)
        self.data['K'] = initial_correlation_dict
        self.data['A'] = initial_acc_dict
        self.data['V'] = initial_var_dict
        self.data['data_A'] = initial_data_acc_dict
        self.data['data_V'] = initial_data_var_dict
        self.data['dataid2entity'] = dataid2entity
        self.data['observed_dataid2acc'] = {}
        self.data['extra_info'] = extra_info
        self.data['dataid2difficulty_level'] = dataid2difficulty_level

        self.lock = threading.Lock()

    def compute(self):
        pass

    def get(self, key):
        return self.data.get(key)

    def update(self, key, value):
        with self.lock:
            self.data[key] = value

    def get_all(self):
        return dict(self.data)



