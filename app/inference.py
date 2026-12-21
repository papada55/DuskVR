"""One real uncached Qwen forward for each accepted request. No lookup of responses."""
from time import perf_counter
from math import isfinite
import json
from pathlib import Path

description={
 'wave':'玩家举起一只手左右挥动向你打招呼',
 'bow':'玩家面对你，低头并向前鞠躬行礼',
 'hand':'玩家朝你伸出右手，似乎在邀请握手',
 'welcome':'玩家面对你，双臂向两侧张开表示欢迎',
 'approach':'玩家正面朝你走近，尚未做出其他手势'}
from runtime_motion import LABELS as labels
description.update(json.loads(Path(__file__).with_name("scenes.json").read_text(encoding="utf8")))
def valid(data):
 return (isinstance(data,dict) and set(data)=={'event','distance','pose'} and type(data['event']) is str
         and data['event'] in description and type(data['distance']) is int and 123<=data['distance']<=360
         and (data['pose'] is None or (isinstance(data['pose'],list) and len(data['pose'])==8
          and all(type(n) is int and abs(n)<=500 for n in data['pose']))))
def prompt(data):
 s='你是游戏里友善的迎宾员。'+description[data['event']]+'。当前距离%d厘米。'%data['distance']
 if data['pose'] is not None:
  s+='当下头部下降%d厘米、前移%d厘米，低头方向分量%d%%，两手横向间距%d厘米，左右手相对头部的高度分别%d、%d厘米，向前伸出%d、%d厘米。'%tuple(data['pose'])
 return s
actions=dict(zip(labels,[
 "向来宾鞠躬回礼","向前微倾点头，简短致意","用手指向远处的方向","双臂张开拥抱欢迎来客","摊开双手表达疑问",
 "举手报名示意","庆祝获胜","挥手回应别人的招呼","立正敬礼","鼓掌喝彩",
 "双手挥别说再见","双手合掌表示感谢","伸出右手和对方握手","招手让对方靠近","侧身让路请对方进门","双手递出物品",
 "双手向下安抚情绪","双臂向上托举鼓励","握拳示意加油","交替挥动双臂加油助威","侧耳倾听说话","伸手向旁边介绍展品","两臂水平展开示范宽度",
 "举起手掌和对方击掌","双手模拟相机框景构图","两臂画出弧线","手指向地面低处","自信亮相展示姿势","摆动手臂跟随音乐跳舞","举起手臂欢呼呐喊"]))
class Decision:
 def __init__(self,folder):
  import os
  os.environ['HF_HUB_OFFLINE']='1'
  os.environ['TRANSFORMERS_OFFLINE']='1'
  if not (folder/'model.safetensors.index.json').exists():
   raise SystemExit("请提供完整的 Qwen3.5-4B 本地模型目录")
  import torch
  from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer
  if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
   raise SystemExit('需要支持 BF16 的 CUDA 显卡。请检查本机驱动。')
  self.model=Qwen3_5ForConditionalGeneration.from_pretrained(str(folder),
      local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
      device_map={'':'cuda'}, attn_implementation='sdpa', use_safetensors=True)
  self.model.eval().requires_grad_(False)
  self.model.config.use_cache=False
  self.model.config.text_config.use_cache=False
  self.tok=AutoTokenizer.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False)
  if (folder/'chat_template.jinja').exists():
   self.tok.chat_template=(folder/'chat_template.jinja').read_text(encoding='utf8')
  self.tok.padding_side='left'
  self.letters='ABCDEFGHIJKLMNOPQRSTUVWXYZabcd'
  ids=[self.tok.encode(c,add_special_tokens=False) for c in self.letters]
  if not all(len(x)==1 for x in ids):raise ValueError("Tokenizer mismatch")
  self.ids=[x[0] for x in ids]
  assert len(labels)==len(set(self.ids))==30
  a=list(labels)
  self.orders=[a[i:]+a[:i] for i in (0,7,14,21,28)]
  self.seq=0

 def score(self,request):
  import torch
  warmup=request is None
  common='你是游戏中的角色。以下为系统测试，仅检查文字格式。选择一个字母。' if warmup else prompt(request)
  texts=['你扮演迎宾员，选一个与对方意图最贴切的社交回应。如果对方做出明确的社交手势，优先用同样的手势回礼。候选如下。\n'+'\n'.join(f'{c}. {actions[i]}' for c,i in zip(self.letters,order))+'\n场景：'+common+'\n哪个选项最匹配？只回答对应的一个字母。' for order in self.orders]
  chat=[self.tok.apply_chat_template([dict(role='user',content=x)],tokenize=False,add_generation_prompt=True,enable_thinking=False) for x in texts]
  batch=self.tok(chat,return_tensors='pt',padding=True,add_special_tokens=False)
  t1=perf_counter()
  self.model.model.rope_deltas=None
  with torch.inference_mode():
   out=self.model(input_ids=batch.input_ids.to('cuda'),attention_mask=batch.attention_mask.to('cuda'),use_cache=False,logits_to_keep=1,return_dict=True)
   if out.past_key_values is not None:raise RuntimeError("Unexpected KV")
   raw=out.logits[:,-1,self.ids].float().cpu().tolist()
  t2=perf_counter()
  if not all(isfinite(x) for row in raw for x in row):raise ValueError("Nonfinite scores")
  logits=[dict(zip(order,row)) for order,row in zip(self.orders,raw)]
  scores={k:sum(row[k] for row in logits)/len(logits) for k in labels}
  if not warmup:self.seq+=1
  return dict(requestId=self.seq,event=None if warmup else request['event'],id=max(scores,key=scores.get),modelMs=(t2-t1)*1000)
