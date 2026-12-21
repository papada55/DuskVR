"""Dusk VR user-level private installation. No pip, shell commands or global writes."""
import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from download import Cancelled, Failure, digest, fetch, make_opener

BASE=Path(__file__).resolve().parents[1]
APP=BASE/'app'
MODEL=BASE/'models/Qwen3.5-4B'
SITE=BASE/'runtime/lib/python3.10/site-packages'
CACHE=BASE/'.downloads'
LOCK=APP/'lock.json'
PLAN=json.loads(LOCK.read_text(encoding='utf8'))
WHEELS=PLAN['wheels']
MODEL_FILES=PLAN['model']+PLAN['graphics']
ITEMS=WHEELS+MODEL_FILES
TOTAL=sum(i['size'] for i in ITEMS)
MARK=SITE/'.dusk-runtime'
# Keep the dependency stamp compatible with 3.0, keyed by the exact lock digest.
READY=BASE/'.ready-3.0'
TAG=digest(LOCK)
TITLE='暮色相逢  ·  Dusk VR'
GB=10**9

def local(item):
    if item['name'] in ('G1','SOMA77'):return APP/'scene'/item['filename']
    if item['name']=='GEAR-SONIC':return BASE/'models/SONIC'/item['filename']
    return (CACHE if item in WHEELS else MODEL)/item['filename']

def good_size(path, n):
    return path.is_file() and not path.is_symlink() and path.stat().st_size == n

def marked(path):
    return path.is_file() and not path.is_symlink() and path.read_text().strip()==TAG

def have_runtime():
    return marked(MARK) and all((SITE/p).is_file() for p in ('torch/__init__.py','torch/lib/libtorch_cuda.so','transformers/__init__.py','tokenizers/__init__.py','numpy/__init__.py','onnxruntime/__init__.py','mujoco/__init__.py'))

def ready():
    return marked(READY) and have_runtime() and all(good_size(local(i),i['size']) for i in MODEL_FILES)

def atomic_stamp(path):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,mode='w') as f:
        f.write(TAG+'\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)

def dialog(message):
    print(message,file=sys.stderr,flush=True)
    if graphic():
        subprocess.run(['zenity','--error','--no-markup','--title='+TITLE,'--width=500','--text='+message],check=False)

def graphic():
    return bool((os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')) and '--no-browser' not in sys.argv and shutil.which('zenity'))

class Progress:
    def __init__(self):
        self.lock=threading.Lock()
        self.cancel=threading.Event()
        self.p=None
        self.last=0
        self.counts={}
        self.status=BASE/'安装进度.txt'
    def __enter__(self):
        if graphic():
            self.p=subprocess.Popen(['zenity','--progress','--title='+TITLE,'--text=准备安装本地千问…','--percentage=0','--width=540','--auto-close','--cancel-label=暂停下载'],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,text=True,encoding='utf8')
        self.show(0,'正在检查已下载文件和可用空间…')
        return self
    def check(self):
        if self.cancel.is_set():
            raise Cancelled()
        if self.p and self.p.poll() is not None:
            if self.p.returncode in (1,5):
                self.cancel.set()
                raise Cancelled()
            self.p=None
    def _emit(self,n,text):
        self.check()
        text=text.replace('\n',' ').replace('<','').replace('>','').replace('&',' ')
        self.last=time.monotonic()
        msg=f'{n}%   {text}'
        print(msg,flush=True)
        if self.status.is_symlink():raise Failure('进度日志路径异常。')
        self.status.write_text(msg+'\n',encoding='utf8')
        if self.p:
            try:
                self.p.stdin.write(f'# {text}\n{n}\n')
                self.p.stdin.flush()
            except BrokenPipeError:
                self.cancel.set()
                raise Cancelled()
    def show(self,n,text):
        with self.lock:self._emit(n,text)
    def amount(self,item,pos):
        with self.lock:
            self.check()
            self.counts[item['filename']]=pos
            if time.monotonic()-self.last<.7:return
            seen=sum(self.counts.values())
            label=item['name'] if item in WHEELS else '动作解码器' if item['name']=='GEAR-SONIC' else item['name'] if item in PLAN['graphics'] else '千问模型'
            self._emit(min(84,int(84*seen/TOTAL)),f'下载与校验   {seen/GB:.2f} / {TOTAL/GB:.2f} GB　·　{label}')
    def retry(self,item,why,attempt):
        with self.lock:
            self._emit(min(84,int(84*sum(self.counts.values())/TOTAL)),f'第 {attempt} 次重试　{item["name"]}　{why}')
    def __exit__(self,kind,exc,tb):
        if exc is None:self.show(100,'安装完成。下次打开可直接离线运行。')
        elif not self.status.is_symlink():
            self.status.write_text(('已暂停，重新双击可继续。' if kind is Cancelled else '安装未完成。'+str(exc)[:300])+'\n',encoding='utf8')
        if self.p:
            with contextlib.suppress(BrokenPipeError):self.p.stdin.close()
            try:self.p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.p.terminate()
                self.p.wait()

def check_space(items,need_site):
    left=0
    for item in items:
        dst=local(item)
        partial=dst.with_name(dst.name+'.part')
        have=dst.stat().st_size if dst.is_file() else partial.stat().st_size if partial.is_file() else 0
        left+=max(0,item['size']-have)
    extra=5_900_000_000 if need_site else 0
    need=left+extra+800_000_000
    if shutil.disk_usage(BASE).free < need:
        raise Failure(f'此目录所在的磁盘还需要至少 {need/GB:.1f} GB 可用空间。可将整个 DuskVR 文件夹移到其他磁盘再继续。')

def fetch_all(items,ui):
    tls=threading.local()
    def task(item):
        ui.check()
        if not hasattr(tls,'opener'):tls.opener=make_opener()
        fetch(item,local(item),ui.amount,tls.opener,ui.retry)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(task,item) for item in items]
        try:
            for job in concurrent.futures.as_completed(jobs):
                job.result()
        except BaseException:
            ui.cancel.set()
            for job in jobs:job.cancel()
            raise

def extract_one(path,dest,ui):
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            ui.check()
            if info.is_dir():continue
            name=PurePosixPath(info.filename)
            mode=info.external_attr>>16
            if name.is_absolute() or '..' in name.parts or '\\' in info.filename or stat.S_ISLNK(mode):
                raise Failure('运行库包含异常路径，已停止。')
            if name.parts[0].endswith('.data'):
                if len(name.parts)<3 or name.parts[1] not in ('purelib','platlib'):continue
                name=PurePosixPath(*name.parts[2:])
            if name.suffix in ('.pyc','.pyo','.pth') or '__pycache__' in name.parts:continue
            target=dest/name
            target.parent.mkdir(exist_ok=True,parents=True)
            if target.exists():
                if digest(target)!=hashlib.sha256(z.read(info)).hexdigest():
                    raise Failure('运行库文件冲突 '+str(name))
                continue
            with z.open(info) as src,target.open('xb') as dst:
                shutil.copyfileobj(src,dst,1024**2)
            target.chmod(0o755 if mode & 0o111 else 0o644)

def install_wheels(ui):
    if SITE.exists():
        raise Failure('运行库已存在，但版本或文件不完整。请将 runtime/lib/python3.10/site-packages 移走后重新打开。')
    with tempfile.TemporaryDirectory(dir=SITE.parent,prefix='.dusk-install-') as temp:
        dest=Path(temp)/'site-packages'
        dest.mkdir()
        total=sum(x['size'] for x in WHEELS)
        done=0
        for ix,item in enumerate(WHEELS,1):
            ui.show(85+int(14*done/total),f'安装运行库　{ix}/{len(WHEELS)}　{item["name"]}')
            extract_one(local(item),dest,ui)
            done+=item['size']
        atomic_stamp(dest/'.dusk-runtime')
        dest.rename(SITE)

def setup():
    if ready():return
    with (BASE/'.install.lock').open('a+b') as fd:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise Failure('正在安装，请查看已有的进度窗口或同目录的「安装进度.txt」。')
        if ready():return
        with Progress() as ui:
            need_site=not have_runtime()
            if not need_site:
                for w in WHEELS:ui.amount(w,w['size'])
            items=sorted(MODEL_FILES+(WHEELS if need_site else []),key=lambda x:-x['size'])
            check_space(items,need_site)
            fetch_all(items,ui)
            if need_site:install_wheels(ui)
            if not have_runtime() or not all(good_size(local(x),x['size']) for x in MODEL_FILES):
                raise Failure('安装结果缺少运行库或模型文件，请重新打开。')
            atomic_stamp(READY)
            if need_site:
                for item in WHEELS:
                    with contextlib.suppress(OSError):local(item).unlink()
                with contextlib.suppress(OSError):CACHE.rmdir()

def main():
    parser=argparse.ArgumentParser(description='Dusk VR 3.2 · 一键安装，离线推理')
    parser.add_argument('--install-only',action='store_true',help='仅安装文件，不启动模型')
    parser.add_argument('--no-browser',action='store_true',help='不自动打开浏览器')
    parser.add_argument('--usb',action='store_true',help='从已授权 PICO 连接')
    parser.add_argument('--serial')
    args=parser.parse_args()
    if not ready() and not args.install_only:
        import ctypes
        try:ctypes.CDLL('libcuda.so.1')
        except OSError:raise Failure('未找到 NVIDIA 驱动，请先确保电脑上的显卡驱动可用。')
    setup()
    if args.install_only:return
    os.environ.update(TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    os.execv(sys.executable,[sys.executable,'-I','-B','-u','-X','utf8','-c',
        "import os,runpy,sys;sys.path.insert(0,os.path.abspath('app'));runpy.run_path(os.path.abspath('app/server.py'),run_name='__main__')",*sys.argv[1:]])

if __name__=='__main__':
    try:main()
    except (KeyboardInterrupt,Cancelled):
        print('已暂停，重新打开可以继续。',flush=True)
        raise SystemExit(130)
    except Exception as exc:
        dialog('安装未完成。'+str(exc)[:420]+'\n已保留可续传的文件。请重新双击启动。')
        raise SystemExit(1)
