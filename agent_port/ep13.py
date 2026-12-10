import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from shlex import quote
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .code_sandbox import MAX_UPLOAD, WIKIPEDIA_TOOL, CodeSandbox, workspace_path
from .ep07 import Agent
from .ep08 import build_search_toolbox, search_compressor
from .ep10 import confirm_pending
from .ep12 import build_process_tools, final_answer
from .file_explorer import FileExplorer
from .llm import object_schema
from .tools import Tool


DEFAULT_PROMPT = '请用 Python 算出 1 到 100 的平方和，再用 Bash 独立核对，给出两次实际执行的结果。'
INSTRUCTIONS = (
    '对需要运行的任务，先实际执行，再根据工具输出回答。需要生成的文件请写入 /workspace。'
    'Python 在同一任务内保留变量，Bash 可以访问同一个 /workspace。'
    '拒绝执行或工具报错时如实说明，用户拒绝后不要通过其他工具重试同一操作。'
    '复杂任务用 create_tasks 跟踪进度，必要时调用 reflection。'
)


@dataclass(frozen=True)
class SandboxSettings:
    workspace: Path
    upload_root: Path | None
    skills_dir: Path | None
    backend: str


def settings_from(env=None, *, explicit=False):
    if env is None:
        env = os.environ
    mode = env.get('CODE_EXECUTION', '').strip()
    engines = {'podman', 'docker'}
    if mode not in {'', 'off', 'disabled', *engines}:
        raise ValueError('CODE_EXECUTION 支持 podman、docker 或 off。')
    if not explicit and mode not in engines:
        return None
    workspace = Path(env.get('SANDBOX_WORKSPACE') or './workspace').resolve()
    if Path.cwd().resolve().is_relative_to(workspace):
        raise ValueError('SANDBOX_WORKSPACE 请使用单独的目录，例如 ./workspace。')
    upload_root = env.get('UPLOAD_ROOT')
    skills_dir = env.get('SKILLS_DIR')
    upload_root = Path(upload_root).resolve() if upload_root else None
    skills_dir = Path(skills_dir).resolve() if skills_dir else None
    if skills_dir and (Path.cwd().resolve().is_relative_to(skills_dir)
                       or skills_dir.is_relative_to(workspace) or workspace.is_relative_to(skills_dir)):
        raise ValueError('SKILLS_DIR 和沙箱工作目录需分开，以保留技能目录的只读权限。')
    return SandboxSettings(workspace, upload_root, skills_dir, mode if mode in engines else 'auto')


def skill_prompt(root):
    if root is None or not root.is_dir():
        return ''
    skills = []
    for folder in root.iterdir():
        descriptor = folder / 'SKILL.md'
        if folder.is_symlink() or descriptor.is_symlink() or not descriptor.is_file():
            continue
        try:
            with descriptor.open(encoding='utf-8-sig') as file:
                header = file.read(8192).splitlines()
        except (OSError, UnicodeError):
            continue
        if not header or header[0].strip() != '---':
            continue
        fields = {}
        for line in header[1:]:
            if line.strip() == '---':
                break
            key, sep, value = line.partition(':')
            if sep:
                fields[key.strip()] = value.strip().strip('"\'')
        else:
            continue
        if fields.get('name') and fields.get('description'):
            path = quote(f'/skills/{folder.name}/SKILL.md')
            skills.append((fields['name'], f"{fields['description']}（用 cat {path} 阅读完整步骤）"))
    if not skills:
        return ''
    return '\n可用技能。匹配任务时先阅读完整说明。\n' + '\n'.join(
        f'- {name} {description}' for name, description in sorted(skills)
    )


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def wikipedia_revisions(title, before_date, limit=10, language='en', output='full', *, timeout=10):
    if not isinstance(language, str) or not re.fullmatch(r'[a-z]+(?:-[a-z]+)*', language) or len(language) > 12:
        raise ValueError('language 必须是 Wikipedia 语言代码，例如 en 或 zh。')
    if not all(isinstance(text, str) and 0 < len(text) <= 500 for text in (title, before_date)):
        raise ValueError('需要 title 和 before_date 文本。')
    if type(limit) is not int or not 1 <= limit <= 50 or output not in ('full', 'content'):
        raise ValueError('limit 必须为 1–50，output 支持 full 或 content。')
    params = urlencode({'action': 'query', 'titles': title, 'prop': 'revisions',
                        'rvprop': 'ids|timestamp|user|content', 'rvslots': 'main',
                        'rvlimit': limit, 'rvstart': before_date, 'rvdir': 'older',
                        'format': 'json', 'formatversion': 2})
    request = Request(f'https://{language}.wikipedia.org/w/api.php?{params}',
                      headers={'User-Agent': 'rust-agent-python-port/0.1 (Wikipedia revision lookup)'})
    try:
        with build_opener(NoRedirect()).open(request, timeout=timeout) as response:
            raw = response.read(4_000_001)
    except (URLError, OSError) as exc:
        raise ValueError(f'Wikipedia 历史版本查询失败：{exc}') from exc
    if len(raw) > 4_000_000:
        raise ValueError('Wikipedia 响应过大，请调小 limit。')
    reply = json.loads(raw)
    if 'error' in reply:
        raise ValueError(f"Wikipedia 历史版本查询失败：{reply['error'].get('info', reply['error'])}")
    pages = reply.get('query', {}).get('pages', [])
    revisions = pages[0].get('revisions', []) if pages else []
    if output == 'content':
        return [revision.get('slots', {}).get('main', {}).get('content') for revision in revisions]
    return revisions


def build_code_tools(sandbox, upload_root=None):
    def upload_file(local_path, sandbox_path=None):
        explorer = FileExplorer(upload_root, None)
        source = explorer.resolve_path(local_path)
        if not source.is_file():
            raise ValueError('上传来源必须是指定目录里的现有文件。')
        destination = workspace_path(source.name if sandbox_path is None else sandbox_path)
        with source.open('rb') as file:
            data = file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise ValueError('上传文件不可超过 16 MiB。')
        return sandbox.upload(destination, data)

    text = {'type': 'string'}
    tools = [
        Tool('execute_python', 'Run Python in the offline sandbox. Variables persist for this task. '
             'Returns stdout, stderr, the last expression, and any error. '
             f'For a Wikipedia page history, call _call_tool("{WIKIPEDIA_TOOL}", '
             '{"title": "...", "before_date": "2023-07-01T00:00:00Z", "limit": 1, "language": "en"}).',
             object_schema({'code': text}), sandbox.execute_python, requires_confirmation=True),
        Tool('bash_tool', 'Run Bash in the sandbox with /workspace as its working directory. '
             'Returns stdout, stderr and exit_code.',
             object_schema({'command': text}), sandbox.run_bash, requires_confirmation=True),
    ]
    if upload_root is not None:
        tools.append(Tool('upload_file', 'Copy a file under the approved host upload directory into /workspace. '
                          'local_path may be relative to that directory. sandbox_path defaults to the filename.',
                          object_schema({'local_path': text, 'sandbox_path': text}, required=['local_path']),
                          upload_file, requires_confirmation=True))
    return {tool.name: tool for tool in tools}


def code_result_status(context, request, status, content):
    if status != 'success' or request['name'] not in {'execute_python', 'bash_tool'}:
        return None
    result = json.loads(content)
    if result.get('error') or result.get('exit_code', 0) != 0:
        return 'error', content
    return None


@contextmanager
def open_tools(settings, *, start=False):
    skills = settings.skills_dir
    if skills is not None and not skills.is_dir():
        raise ValueError('SKILLS_DIR 必须是已有目录。')
    with CodeSandbox(settings.workspace, skills, wikipedia_revisions, backend=settings.backend) as sandbox:
        if start:
            sandbox.start()
        yield build_code_tools(sandbox, settings.upload_root), '\n' + INSTRUCTIONS + skill_prompt(skills)


def run_sandbox(client, prompt, *, settings, trace=False, max_steps=12, before_llm=(), confirm=confirm_pending):
    final = Tool('final_answer', 'Submit the final answer in a separate call after seeing tool results.',
                 object_schema({'text': {'type': 'string'}}), final_answer)

    def check_final_call(context, request):
        if request['name'] == 'final_answer' and len(context.events[-1].content) > 1:
            return '请先读取本轮工具结果，再单独调用 final_answer。'
        return None

    with open_tools(settings, start=True) as (code_tools, instructions):
        toolbox = build_search_toolbox() | build_process_tools() | code_tools
        agent = Agent(client, toolbox, instructions=instructions, max_steps=max_steps,
                      before_tool=(check_final_call,), before_llm=before_llm, ordered_tools=True,
                      after_tool=(search_compressor(client, trace=trace), code_result_status))
        return agent.run(prompt, trace=trace, final_tool=final, confirm=confirm)
