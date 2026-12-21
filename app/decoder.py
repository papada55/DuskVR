"""Exact pinned SONIC decoder graph: [64|930], nine FP32 affine layers,
SiLU after each of the first eight. Read only the original ONNX tensors.
The byte layout is valid for this single checked model revision exclusively.
"""
import hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch

class Sonic:
    def __init__(self,path,layout):
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=layout['sha256']:
            raise ValueError('SONIC 模型校验失败，请检查 models/SONIC 中的文件')
        torch.set_float32_matmul_precision('highest')
        def tensor(pair):
            at,shape=pair
            return torch.from_numpy(np.frombuffer(raw,dtype='<f4',count=int(np.prod(shape)),offset=at).copy().reshape(shape)).to('cuda')
        self.layers=[(tensor(w).T.contiguous(),tensor(b)) for w,b in layout['layers']]
        del raw
        # Refuse to start if the torch execution disagrees with ONNX Runtime.
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=2
        opt.inter_op_num_threads=1
        ref=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
        name=ref.get_inputs()[0].name
        rng=np.random.default_rng(301)
        self.check_delta=0.
        for scale in (0.,.01,.25,1.):
            x=rng.standard_normal((1,994),dtype=np.float32)*scale
            expected=ref.run(None,{name:x})[0]
            actual=self(x)
            if actual.shape!=(1,29) or not np.allclose(actual,expected,rtol=1e-4,atol=1e-4):
                raise ValueError('SONIC 与参考解码结果不一致，已停止')
            self.check_delta=max(self.check_delta,float(np.max(np.abs(actual-expected))))

    @torch.inference_mode()
    def __call__(self,obs):
        x=torch.from_numpy(obs).to(device='cuda')
        for i,(w,b) in enumerate(self.layers):
            x=torch.nn.functional.linear(x,w,b)
            if i<8:x=torch.nn.functional.silu(x)
        return x.cpu().numpy()
