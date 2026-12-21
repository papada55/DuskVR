"""HTTPS downloads, pinned hashes, and resumable partials. Standard library only."""
import hashlib
import http.client
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

class Failure(Exception):
    pass

class Cancelled(Exception):
    pass

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, url):
        if urllib.parse.urlsplit(url).scheme != 'https':
            raise Failure('下载源返回了不安全的重定向，已中止。')
        return super().redirect_request(req, fp, code, msg, headers, url)

def make_opener():
    context = ssl.create_default_context()
    ubuntu_certs = Path('/etc/ssl/certs/ca-certificates.crt')
    if ubuntu_certs.is_file():
        context.load_verify_locations(cafile=str(ubuntu_certs))
    return urllib.request.build_opener(HTTPSRedirect(),urllib.request.HTTPSHandler(context=context))

def chunk(item, part, progress, opener):
    size = item['size']
    pos = part.stat().st_size if part.exists() else 0
    if pos >= size:
        return
    headers = {'User-Agent':'DuskVR-Installer/3.2', 'Accept-Encoding':'identity'}
    if pos:
        headers['Range'] = 'bytes=%d-' % pos
    if urllib.parse.urlsplit(item['url']).scheme != 'https':
        raise Failure('只支持 HTTPS 下载。')
    with opener.open(urllib.request.Request(item['url'],headers=headers),timeout=40) as response:
        if response.status == 206:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
            if not match or int(match[1]) != pos or int(match[3]) != size or not pos <= int(match[2]) < size:
                raise OSError('inconsistent range')
            end = int(match[2])+1
        elif response.status == 200:
            # A server which ignores Range returned the whole object. Never append it.
            pos,end = 0,size
        else:
            raise OSError('unexpected HTTP status')
        length = response.headers.get('Content-Length')
        if length is not None and (not length.isdigit() or int(length) != end-pos):
            raise OSError('incorrect response length')
        with part.open('ab' if pos else 'wb') as dst:
            while pos < end:
                block = response.read(min(512*1024,end-pos))
                if not block:
                    raise OSError('incomplete response')
                dst.write(block)
                pos += len(block)
                progress(item,pos)
            dst.flush()
            os.fsync(dst.fileno())

def fetch(item, target, progress, opener=None, retry=None):
    if target.is_symlink():
        raise Failure('目标是符号链接，请在新文件夹中解压安装包。')
    size = item['size']
    if target.is_file():
        if target.stat().st_size == size and digest(target)==item['sha256']:
            progress(item,size)
            return
        # Never clobber an existing user file.
        raise Failure('文件损坏或已更改，请移走该文件再重试。\n'+str(target))
    target.parent.mkdir(exist_ok=True,parents=True)
    part = target.with_name(target.name+'.part')
    if part.is_symlink() or (part.exists() and not part.is_file()):
        raise Failure('下载暂存路径异常。')
    if part.exists() and part.stat().st_size>size:
        raise Failure('暂存文件超出预期大小，请移走 '+part.name)
    opener=opener or make_opener()
    bad_hashes=0
    for attempt in range(5):
        try:
            while not part.exists() or part.stat().st_size < size:
                chunk(item,part,progress,opener)
            if part.stat().st_size==size and digest(part)==item['sha256']:
                part.replace(target)
                progress(item,size)
                return
            bad_hashes+=1
            part.unlink()
            if bad_hashes>1:
                raise Failure('两次文件校验不一致，已拒绝使用 '+item['filename'])
            why='SHA-256 校验失败，重新下载该文件'
        except (OSError, http.client.HTTPException) as error:
            if isinstance(error, urllib.error.HTTPError):
                why='HTTP '+str(error.code)
                error.close()
            elif isinstance(error,urllib.error.URLError):
                why=str(error.reason)[:120]
            elif getattr(error,'errno',None) in (13,28,30,122):
                raise Failure('写入失败，请确认剩余空间和目录写入权限。') from error
            else:
                why=type(error).__name__
        if attempt < 4:
            if retry:retry(item,why,attempt+1)
            time.sleep(min(2**attempt,8))
    raise Failure('无法下载 '+item['filename']+'（'+why+'）。\n请检查 '+urllib.parse.urlsplit(item['url']).hostname+' 的网络连接，重新双击可以续传。')
