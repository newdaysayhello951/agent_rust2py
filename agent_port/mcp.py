import json
import subprocess
import sys
from functools import partial
from queue import Empty, Queue
from threading import Thread

from .http import ApiError
from .tools import Tool


PROTOCOL_VERSION = '2025-06-18'


def write_message(stream, message):
    line = json.dumps({'jsonrpc': '2.0', **message}, ensure_ascii=False, allow_nan=False)
    stream.write(line.encode('utf-8') + b'\n')
    stream.flush()


def rpc_error(code, message):
    return {'error': {'code': code, 'message': message}}


def handle_request(request, toolbox, server_name):
    method = request['method']
    params = request.get('params', {})
    if not isinstance(params, dict):
        return rpc_error(-32602, 'Invalid params')
    if method == 'initialize':
        return {'result': {'protocolVersion': PROTOCOL_VERSION, 'capabilities': {'tools': {}},
                           'serverInfo': {'name': server_name, 'version': '1.0.0'}}}
    if method == 'ping':
        return {'result': {}}
    if method == 'tools/list':
        return {'result': {'tools': [{'name': tool.name, 'description': tool.description,
                                     'inputSchema': tool.parameters} for tool in toolbox.values()]}}
    if method != 'tools/call':
        return rpc_error(-32601, 'Method not found')

    name = params.get('name')
    arguments = params.get('arguments', {})
    if not isinstance(name, str) or name not in toolbox:
        return rpc_error(-32602, 'Unknown tool')
    if not isinstance(arguments, dict):
        return rpc_error(-32602, 'Tool arguments must be an object')
    try:
        value = toolbox[name].execute(**arguments)
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        return {'result': {'content': [{'type': 'text', 'text': text}]}}
    except (ApiError, ArithmeticError, KeyError, OSError, TypeError, ValueError) as exc:
        return {'result': {'isError': True, 'content': [{'type': 'text', 'text': str(exc)}]}}


def serve_stdio(toolbox, *, server_name):
    for line in sys.stdin.buffer:
        try:
            request = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            write_message(sys.stdout.buffer, {'id': None, **rpc_error(-32700, 'Parse error')})
            continue

        if not isinstance(request, dict) or request.get('jsonrpc') != '2.0' or not isinstance(request.get('method'), str):
            write_message(sys.stdout.buffer, {'id': None, **rpc_error(-32600, 'Invalid request')})
            continue
        if 'id' not in request:
            continue
        request_id = request['id']
        if type(request_id) not in (str, int):
            write_message(sys.stdout.buffer, {'id': None, **rpc_error(-32600, 'Invalid request ID')})
            continue
        reply = handle_request(request, toolbox, server_name)
        write_message(sys.stdout.buffer, {'id': request_id, **reply})


class McpClient:
    def __init__(self, module):
        self.module = module
        self.process = None

    def __enter__(self):
        self.responses = Queue()
        self.next_id = 1
        self.process = subprocess.Popen([sys.executable, '-m', self.module],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.reader = Thread(target=self.read_stdout, args=(self.process.stdout, self.responses), daemon=True)
        self.reader.start()
        try:
            server = self.request('initialize', {'protocolVersion': PROTOCOL_VERSION, 'capabilities': {},
                                                 'clientInfo': {'name': 'agent-port', 'version': '1.0.0'}})
            if server.get('protocolVersion') != PROTOCOL_VERSION:
                raise ApiError(f"MCP 协议版本不兼容：{server.get('protocolVersion')}")
            write_message(self.process.stdin, {'method': 'notifications/initialized'})
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def read_stdout(stream, responses):
        try:
            for line in stream:
                responses.put(line)
        finally:
            responses.put(None)

    def close(self):
        if self.process is None:
            return
        process = self.process
        self.process = None
        try:
            process.stdin.close()
        finally:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            self.reader.join()
            process.stdout.close()

    def request(self, method, params=None):
        if self.process is None:
            raise ApiError('MCP 客户端需要先连接。')
        request_id = self.next_id
        self.next_id += 1
        try:
            write_message(self.process.stdin, {'id': request_id, 'method': method, 'params': params or {}})
            line = self.responses.get(timeout=30)
        except Empty as exc:
            self.close()
            raise ApiError(f'MCP 请求超时：{method}') from exc
        except OSError as exc:
            raise ApiError(f'MCP 子进程连接失败：{method}') from exc
        if line is None:
            raise ApiError('MCP 子进程已经退出。')
        reply = json.loads(line)
        if not isinstance(reply, dict) or reply.get('jsonrpc') != '2.0' or reply.get('id') != request_id:
            raise ApiError('MCP 响应与当前请求不匹配。')
        if 'error' in reply:
            raise ApiError(reply['error']['message'])
        return reply['result']

    def list_tools(self):
        return self.request('tools/list')['tools']

    def call_tool(self, name, /, **arguments):
        reply = self.request('tools/call', {'name': name, 'arguments': arguments})
        text = '\n'.join(block['text'] for block in reply['content'] if block['type'] == 'text')
        if reply.get('isError'):
            raise ApiError(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    def toolbox(self):
        tools = {}
        for info in self.list_tools():
            name = info['name']
            tools[name] = Tool(name, info.get('description', ''), info['inputSchema'], partial(self.call_tool, name))
        return tools
