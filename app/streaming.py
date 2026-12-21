"""One local simulation per accepted event. The request thread handles I/O separately."""
import base64
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
from threading import Event
from time import monotonic
from runtime_motion import MotionEngine, LABELS
from retarget import SomaStream
from inference import Decision, valid

class Session:
    def __init__(self,root):
        self.jobs=ThreadPoolExecutor(max_workers=1,thread_name_prefix='dusk')
        self.jobs.submit(self.open,root).result()

    def open(self,root):
        import torch
        torch.set_num_threads(1)
        self.brain=Decision(root/'models/Qwen3.5-4B')
        self.brain.score(None)
        self.motion=MotionEngine(root/'app/scene/scene_43dof.xml',root/'models/SONIC/model_decoder.onnx')
        self.previews=0

    @staticmethod
    def valid(req,preview):
        if not preview:return valid(req)
        return isinstance(req,dict) and set(req)=={'id'} and type(req['id']) is int and req['id'] in LABELS

    def run(self,req,preview,start,output,cancelled):
        try:
            if preview:
                self.previews+=1
                choice=dict(requestId=self.previews,event='preview',id=req['id'],modelMs=0)
            else:
                choice=self.brain.score(req)
            if cancelled():return
            if monotonic()-start>=1:raise RuntimeError('推理超过一秒，已撤销')
            stream=SomaStream(self.motion.model)
            output.put(dict(type='start',mode='preview' if preview else 'qwen',**choice))
            batch=[]
            for phase,q,tok in self.motion.generate(choice['id'],cancelled):
                if phase<0:continue
                batch.append(stream.push(q).tobytes())
                if len(batch)==4 or phase==298:
                    output.put(dict(type='frames',first=phase+1-len(batch),data=base64.b64encode(b''.join(batch)).decode('ascii')))
                    batch.clear()
            if cancelled():return
            stats=self.motion.stats
            if not (stats['complete'] and stats['returned']):raise RuntimeError('动作未完成')
            output.put(dict(type='end',stats=stats.copy()))
        except Exception as e:
            print('动作请求中断',type(e).__name__,str(e)[:300],flush=True)
            output.put(dict(type='error',message=str(e)[:100] if isinstance(e,RuntimeError) and str(e).startswith(('仿真','单步','自训','推理','生成')) else '动作生成异常'))
        finally:output.put(None)

    def respond(self,req,preview,send,stopping):
        queue=SimpleQueue()
        closed=Event()
        fut=self.jobs.submit(self.run,req,preview,monotonic(),queue,lambda:closed.is_set() or stopping.is_set())
        try:
            while True:
                message=queue.get()
                if message is None:break
                send(message)
        finally:
            closed.set()
            fut.result()
