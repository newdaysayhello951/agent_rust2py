"""Container entry point. The host communicates with it over JSON lines."""

import ast
import base64
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryFile
from uuid import uuid4


WORKSPACE = Path('/workspace')
MAX_OUTPUT = 20_000
PROTOCOL_IN = sys.stdin
PROTOCOL_OUT = sys.stdout


class ExecutionTimeout(BaseException):
    pass


class CapturedText(io.StringIO):
    def write(self, text):
        remaining = MAX_OUTPUT - self.tell()
        if remaining > 0:
            super().write(text[:remaining])
            if len(text) > remaining:
                super().write('\n[输出已截断]')
        return len(text)


def stop_execution(signum, frame):
    raise ExecutionTimeout('Python 执行超时。')


def send(message):
    print(json.dumps(message, ensure_ascii=True), file=PROTOCOL_OUT, flush=True)


def call_host_tool(tool_name, args):
    send({'type': 'tool_call', 'name': tool_name, 'args': args})
    response = json.loads(PROTOCOL_IN.readline())
    if 'error' in response:
        raise RuntimeError(response['error'])
    return response['result']


def execute_python(code, timeout, scope):
    stdout, stderr = CapturedText(), CapturedText()
    value, error = None, None
    try:
        tree = ast.parse(code, '<sandbox>', 'exec')
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        if hasattr(signal, 'setitimer'):
            signal.setitimer(signal.ITIMER_REAL, timeout)
        with redirect_native_output(stdout, stderr):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(compile(tree, '<sandbox>', 'exec'), scope)
                if last is not None:
                    result = eval(compile(ast.Expression(last.value), '<sandbox>', 'eval'), scope)
                    if result is not None:
                        value = repr(result)[:MAX_OUTPUT]
    except BaseException as exc:
        error = {'name': type(exc).__name__, 'value': str(exc)[:MAX_OUTPUT],
                 'traceback': traceback.format_exc(limit=8)[:MAX_OUTPUT]}
    finally:
        if hasattr(signal, 'setitimer'):
            signal.setitimer(signal.ITIMER_REAL, 0)
    return {'stdout': stdout.getvalue(), 'stderr': stderr.getvalue(), 'value': value, 'error': error}


@contextlib.contextmanager
def redirect_native_output(stdout, stderr):
    with TemporaryFile() as native_stdout, TemporaryFile() as native_stderr:
        original_stdout, original_stderr = os.dup(1), os.dup(2)
        try:
            os.dup2(native_stdout.fileno(), 1)
            os.dup2(native_stderr.fileno(), 2)
            yield
        finally:
            os.dup2(original_stdout, 1)
            os.dup2(original_stderr, 2)
            os.close(original_stdout)
            os.close(original_stderr)
            stdout.write(read_output(native_stdout))
            stderr.write(read_output(native_stderr))


def read_output(file):
    file.seek(0)
    raw = file.read(MAX_OUTPUT + 1)
    text = raw[:MAX_OUTPUT].decode('utf-8', errors='replace')
    return text + '\n[输出已截断]' if len(raw) > MAX_OUTPUT else text


def execute_bash(command, timeout):
    with TemporaryFile() as stdout, TemporaryFile() as stderr:
        result = subprocess.run(
            ['timeout', '--kill-after=2s', f'{timeout}s', 'bash', '--noprofile', '--norc', '-c', command],
            cwd=WORKSPACE, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, check=False,
        )
        return {'exit_code': result.returncode, 'stdout': read_output(stdout), 'stderr': read_output(stderr)}


def write_upload(path, encoded):
    parts = path.split('/')
    if any(part in {'', '.', '..'} for part in parts):
        raise ValueError('上传目标必须位于 /workspace。')
    # Resolve each directory without following symlinks created by sandbox code.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(WORKSPACE, flags)
    try:
        for part in parts[:-1]:
            try:
                os.mkdir(part, dir_fd=directory)
            except FileExistsError:
                pass
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        data = base64.b64decode(encoded, validate=True)
        temporary = '.ep13-upload-' + uuid4().hex
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=directory)
        try:
            with os.fdopen(fd, 'wb') as file:
                file.write(data)
            # Replace the directory entry without following links at the destination.
            os.replace(temporary, parts[-1], src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            try:
                os.unlink(temporary, dir_fd=directory)
            except FileNotFoundError:
                pass
        return {'path': f'/workspace/{path}'}
    finally:
        os.close(directory)


def main():
    global PROTOCOL_OUT
    PROTOCOL_OUT = os.fdopen(os.dup(1), 'w', encoding='utf-8')
    if hasattr(signal, 'SIGALRM'):
        signal.signal(signal.SIGALRM, stop_execution)
    scope = {'__name__': '__sandbox__', '_call_tool': call_host_tool}
    send({'type': 'ready'})
    for line in PROTOCOL_IN:
        request = json.loads(line)
        action = request['type']
        if action == 'shutdown':
            return
        try:
            if action == 'exec':
                result = execute_python(request['code'], request['timeout'], scope)
            elif action == 'bash':
                result = execute_bash(request['command'], request['timeout'])
            elif action == 'upload':
                result = write_upload(request['path'], request['data'])
            else:
                raise ValueError('未知沙箱操作。')
            send({'type': 'result', 'id': request['id'], 'result': result})
        except Exception as exc:
            send({'type': 'result', 'id': request['id'], 'error': str(exc)})


if __name__ == '__main__':
    main()
