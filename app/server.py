"""Serve Dusk VR on loopback. Local BF16 model. USB requires explicit selection."""
import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import threading
import time

PORT=8877
INDEX=Path(__file__).resolve().parents[1]/'index.html'
HOSTS={f'localhost:{PORT}',f'127.0.0.1:{PORT}'}

@contextmanager
def pico(enabled, serial):
    if not enabled:
        yield
        return
    adb=shutil.which('adb')
    if not adb:
        raise SystemExit('未找到 adb。请将 Android 平台工具加入 PATH。')
    rows=subprocess.check_output([adb,'devices'],text=True).splitlines()
    ids=[r.split()[0] for r in rows if r.endswith('\tdevice') and ':' not in r and not r.startswith('emulator-')]
    chosen=serial or (ids[0] if len(ids)==1 else None)
    if chosen not in ids:
        raise SystemExit('请连接一台已授权的 PICO，或用 --serial 选择。')
    cmd=[adb,'-s',chosen]
    props=[subprocess.check_output([*cmd,'shell','getprop','ro.product.'+k],text=True).strip() for k in ('manufacturer','brand','model')]
    if 'pico' not in ' '.join(props).lower():
        raise SystemExit('所选 USB 设备未报告 PICO 标识，未做端口映射。')
    port=f'tcp:{PORT}'
    subprocess.run([*cmd,'reverse','--no-rebind',port,port],check=True)
    try:
        yield
    finally:
        subprocess.run([*cmd,'reverse','--remove',port],check=False)

class Server(ThreadingHTTPServer):
    daemon_threads=False
    def get_request(self):
        conn,peer=super().get_request()
        conn.settimeout(3)
        return conn,peer

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass
    def reply(self,code,body=b'',mime='application/json'):
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        try:self.wfile.write(body)
        except (ConnectionError,TimeoutError):pass
    def do_GET(self):
        if self.headers.get('Host') not in HOSTS or self.path not in ['/','/index.html']:
            return self.reply(404)
        self.reply(200,self.server.page,'text/html; charset=utf-8')
    def do_POST(self):
        s=self.server
        host=self.headers.get('Host')
        if not s.engine or self.path not in ('/infer','/preview','/quit') or host not in HOSTS or self.headers.get('Origin')!='http://'+host or self.headers.get('X-Soma-Key')!=s.key:
            return self.reply(403)
        if self.path=='/quit':
            self.reply(200,b'{"ok":true}')
            s.stopping.set()
            return
        try:
            size=int(self.headers['Content-Length'])
            if self.headers.get_content_type()!='application/json' or not 0<size<=512 or 'Transfer-Encoding' in self.headers:
                return self.reply(400)
            req=json.loads(self.rfile.read(size))
            preview=self.path=="/preview"
            if not s.engine.valid(req,preview):return self.reply(400)
        except (ValueError,TypeError,TimeoutError):return self.reply(400)
        if not s.gate.acquire(blocking=False):return self.reply(429)
        try:
            s.last=time.monotonic()
            self.close_connection=True
            self.send_response(200)
            self.send_header("Content-Type","application/x-ndjson")
            self.send_header("Cache-Control","no-store")
            self.send_header("Connection","close")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()
            def send(msg):
                self.wfile.write(json.dumps(msg,allow_nan=False,separators=(',',':')).encode()+b'\n')
            s.engine.respond(req,preview,send,s.stopping)
        except (ConnectionError,TimeoutError):
            pass
        except Exception as error:
            print('推理连接中断',type(error).__name__,flush=True)
        finally:
            s.gate.release()

import os
import sys
import errno
import traceback

URL=f'http://localhost:{PORT}/'
ROOT=INDEX.parent
MODEL=ROOT/'models/Qwen3.5-4B'

def gui(program,*args,wait=False,**kwargs):
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        return None
    executable=shutil.which(program)
    if executable:
        try:
            proc=subprocess.Popen([executable,*args],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,**kwargs)
            if wait:proc.wait()
            return proc
        except OSError:pass
    return None

@contextmanager
def loading(enabled):
    p=None
    if enabled:
        p=gui('zenity','--progress','--title=暮色相逢 · Dusk VR','--text=正在加载千问、自训动作生成器和 SONIC，完成后会打开浏览器。','--width=440','--pulsate','--auto-close','--no-cancel',stdin=subprocess.PIPE)
    try:yield
    finally:
        if p:
            try:p.stdin.close()
            except BrokenPipeError:pass
            try:p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait()

def main():
    parser=argparse.ArgumentParser(description='Dusk VR · 本地千问实时推理')
    parser.add_argument('--usb',action='store_true',help='映射到已授权的 PICO')
    parser.add_argument('--serial')
    parser.add_argument('--no-browser',action='store_true',help='仅使用终端，不自动打开浏览器')
    args=parser.parse_args()
    os.environ.update(TORCH_DISABLE_NATIVE_JIT='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    with Server(('127.0.0.1',PORT),Handler) as s, pico(args.usb,args.serial):
        from skin import page
        s.page=page(ROOT)
        s.gate=threading.Lock()
        s.stopping=threading.Event()
        s.key=secrets.token_hex(24)
        marker=b'const SOMA_TOKEN=""'
        if s.page.count(marker)!=1:raise RuntimeError('网页与服务版本不一致，请重新解压。')
        s.page=s.page.replace(marker,('const SOMA_TOKEN="'+s.key+'"').encode())
        with loading(not args.no_browser):
            from streaming import Session
            print('正在加载本地 Qwen3.5-4B…',flush=True)
            s.engine=Session(ROOT)
            import torch
            print(f'{torch.cuda.get_device_name()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | GPU allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB',flush=True)
        print('实时推理已就绪。打开 '+URL+'   Ctrl+C 退出',flush=True)
        s.timeout=.25
        s.last=time.monotonic()
        if not args.no_browser:
            launched=gui('xdg-open',URL) or gui('gio','open',URL)
            if not launched:gui('zenity','--info','--title=暮色相逢','--text=请手动用浏览器打开 '+URL)
        try:
            while not s.stopping.is_set() and time.monotonic()-s.last<900:
                s.handle_request()
        except KeyboardInterrupt:pass
        finally:
            s.stopping.set()
            s.engine.jobs.shutdown(wait=True)
    print('本机服务已停止。',flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:sys.exit(130)
    except (SystemExit,Exception) as exc:
        if isinstance(exc,SystemExit) and isinstance(exc.code,int):raise
        if isinstance(exc,OSError) and exc.errno==errno.EADDRINUSE:
            msg='本机 8877 端口正忙。如果已打开暮色相逢，请返回原来的网页。'
        elif 'out of memory' in str(exc).lower():
            msg='显存不足，请关闭其他占用显卡的应用后重新启动。'
        else:msg=str(exc)[:450]
        traceback.print_exc()
        if '--no-browser' not in sys.argv:
            gui('zenity','--error','--no-markup','--title=暮色相逢 · 启动失败','--width=460','--text='+msg,wait=True)
        sys.exit(1)
