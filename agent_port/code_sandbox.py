import base64
import json
import os
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from queue import Empty, Full, Queue
from tempfile import TemporaryFile
from threading import Thread
from time import monotonic
from uuid import uuid4

from .http import ApiError


IMAGE = 'localhost/ai-agent-sandbox:latest'
TIMEOUT = 30
MAX_UPLOAD = 16 * 1024 * 1024
MAX_FRAME = 2_000_000
WIKIPEDIA_TOOL = 'get_wikipedia_revisions'


def workspace_path(value):
    if not isinstance(value, str) or any(char in value for char in ('\\', ':', '\0')):
        raise ValueError('沙箱路径必须使用 / 分隔。')
    path = PurePosixPath(value)
    if path.is_absolute():
        if not path.is_relative_to('/workspace'):
            raise ValueError('沙箱路径必须位于 /workspace。')
        path = path.relative_to('/workspace')
    if not path.parts or '..' in path.parts:
        raise ValueError('沙箱路径必须指向 /workspace 中的文件。')
    return path.as_posix()


def mount_source(path):
    if os.name != 'nt':
        return path.as_posix()
    if len(path.drive) != 2 or not path.drive.endswith(':'):
        raise ValueError('Windows 沙箱目录必须位于 Podman WSL 可访问的本地驱动器。')
    return PurePosixPath('/mnt', path.drive[0].lower(), *path.parts[1:]).as_posix()


def bind_mount(path, target, *, read_only=False, native_windows=False):
    source = path.as_posix() if native_windows else mount_source(path)
    if ',' in source or '"' in source:
        raise ValueError('Podman 挂载目录不能包含逗号或引号。')
    mode = ',ro' if read_only else ''
    return f'type=bind,source={source},target={target}{mode}'


class CodeSandbox:
    def __init__(self, workspace, skills_dir, wikipedia, *, backend='podman'):
        self.workspace = workspace
        self.skills_dir = skills_dir
        self.wikipedia = wikipedia
        self.backend = backend
        self.process = None
        self.engine = None
        self.engine_prefix = []
        self.name = None
        self.stderr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def command(self):
        native_windows = os.name == 'nt' and self.engine == 'docker' and len(self.engine_prefix) == 1
        args = [
            *self.engine_prefix, 'run', '--rm', '--interactive', '--name', self.name, '--pull=never',
            '--network=none', '--cap-drop=ALL', '--security-opt=no-new-privileges',
            '--read-only', '--tmpfs=/tmp:rw,nosuid,nodev,size=128m', '--log-driver=none',
            '--memory=768m', '--pids-limit=96', '--cpus=2', '--workdir=/workspace',
            '--mount', bind_mount(self.workspace, '/workspace', native_windows=native_windows),
        ]
        if self.engine == 'podman' and (os.name == 'nt' or os.getuid() != 0):
            args.append('--userns=keep-id')
        if self.engine == 'docker' and os.name != 'nt':
            args.extend(('--user', f'{os.getuid()}:{os.getgid()}'))
        if self.skills_dir is not None:
            args.extend(('--mount', bind_mount(self.skills_dir, '/skills', read_only=True,
                                              native_windows=native_windows)))
        return [*args, IMAGE]

    def find_engine(self):
        candidates = ('podman', 'docker') if self.backend == 'auto' else (self.backend,)
        for engine in candidates:
            if executable := shutil.which(engine):
                return engine, [executable]
            if engine == 'docker' and os.name == 'nt' and (wsl := shutil.which('wsl')):
                return engine, [wsl, '--exec', 'docker']
        raise ApiError(f'找不到 EP13 的容器引擎（{self.backend}）。请使用可用的 Podman 或 Docker。')

    def start(self):
        if self.process is not None:
            return
        self.engine, self.engine_prefix = self.find_engine()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.name = 'agent-port-ep13-' + uuid4().hex
        self.stderr = TemporaryFile()
        frames = Queue(maxsize=8)
        self.frames = frames
        try:
            self.process = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.stderr)
            Thread(target=self.read_frames, args=(self.process.stdout, frames), daemon=True).start()
            if self.receive(monotonic() + TIMEOUT) != {'type': 'ready'}:
                raise ApiError('容器 Python 运行器没有完成握手。')
        except (OSError, ValueError, RuntimeError) as exc:
            self.stderr.seek(0)
            raw = self.stderr.read(2000)
            encoding = 'utf-16-le' if b'\x00' in raw else 'utf-8'
            detail = raw.decode(encoding, errors='replace').strip()
            self.close()
            raise ApiError(f'EP13 沙箱启动失败：{detail or exc}') from exc

    @staticmethod
    def read_frames(stream, frames):
        try:
            while line := stream.readline(MAX_FRAME + 1):
                if len(line) > MAX_FRAME or not line.endswith(b'\n'):
                    break
                frames.put_nowait(line)
        except (OSError, ValueError, Full):
            pass
        finally:
            try:
                frames.put_nowait(None)
            except Full:
                pass

    def receive(self, deadline):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise ApiError('沙箱响应超时。')
        try:
            line = self.frames.get(timeout=remaining)
        except Empty as exc:
            raise ApiError('沙箱响应超时。') from exc
        if not line:
            raise ApiError('沙箱运行器已退出，或返回了过大的响应。')
        reply = json.loads(line)
        if not isinstance(reply, dict):
            raise ApiError('沙箱响应格式无效。')
        return reply

    def send(self, data):
        self.process.stdin.write(json.dumps(data).encode('ascii') + b'\n')
        self.process.stdin.flush()

    def host_reply(self, request, remaining):
        try:
            if request.get('name') != WIKIPEDIA_TOOL or not isinstance(request.get('args'), dict):
                raise ValueError('沙箱仅能调用已注册的 Wikipedia 历史版本接口。')
            return {'result': self.wikipedia(**request['args'], timeout=min(remaining, 10))}
        except (RuntimeError, ValueError, TypeError) as exc:
            return {'error': str(exc)}

    def request(self, action, **payload):
        self.start()
        request_id = uuid4().hex
        deadline = monotonic() + TIMEOUT + 5
        try:
            self.send({'type': action, 'id': request_id, 'timeout': TIMEOUT, **payload})
            while True:
                reply = self.receive(deadline)
                if action == 'exec' and reply.get('type') == 'tool_call':
                    self.send(self.host_reply(reply, max(0.1, deadline - monotonic())))
                    continue
                if reply.get('type') != 'result' or reply.get('id') != request_id:
                    raise ApiError('沙箱返回了不匹配的请求编号。')
                break
        except (OSError, RuntimeError, ValueError):
            self.close()
            raise
        if 'error' in reply:
            raise ValueError(reply['error'])
        if not isinstance(reply.get('result'), dict):
            self.close()
            raise ApiError('沙箱结果格式无效。')
        return reply['result']

    def execute_python(self, code):
        return self.request('exec', code=code)

    def run_bash(self, command):
        return self.request('bash', command=command)

    def upload(self, destination, data):
        return self.request('upload', path=destination, data=base64.b64encode(data).decode('ascii'))

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    self.send({'type': 'shutdown'})
                    self.process.wait(timeout=1)
                except (OSError, subprocess.TimeoutExpired):
                    self.process.kill()
                    self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None
        if self.name:
            try:
                subprocess.run([*self.engine_prefix, 'rm', '--force', self.name],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self.name = None
        if self.stderr is not None:
            self.stderr.close()
            self.stderr = None
