import base64
import csv
import os
import shutil
import stat
from pathlib import Path, PurePosixPath
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from .http import ApiError, request_json
from .llm import configured_model, object_schema
from .tools import Tool


IMAGE_TYPES = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
               '.webp': 'image/webp', '.gif': 'image/gif'}
PROTECTED_DIRECTORIES = {'.git', '.agents', '.codex', '.aws'}


class FileExplorer:
    def __init__(self, root, client):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError('文件探索路径必须是目录。')
        self.client = client

    def resolve_path(self, value):
        if not isinstance(value, (str, os.PathLike)):
            raise ValueError('文件路径必须是文本。')
        target = (self.root / value).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError('文件路径超出指定的探索目录。')
        parts = [part.casefold() for part in target.relative_to(self.root).parts]
        if any(part in PROTECTED_DIRECTORIES or part == '.env' or part.startswith('.env.') or ':' in part
               for part in parts):
            raise ValueError('该路径属于受保护的项目配置。')
        return target

    def list_files(self, path='.'):
        directory = self.resolve_path(path)
        if not directory.is_dir():
            raise ValueError('要列出的路径必须是现有目录。')
        folders, files = [], []
        for entry in directory.iterdir():
            if entry.name.startswith('.'):
                continue
            if entry.is_dir():
                folders.append(f'{entry.name}/')
            else:
                files.append(entry.name)
        listing = sorted(folders) + sorted(files)
        return '\n'.join([f'Directory: {directory.relative_to(self.root)}', *(f'- {entry}' for entry in listing)])

    def read_file(self, file_path, start_line=1, end_line=-1):
        path = self.resolve_path(file_path)
        if path.suffix.casefold() == '.csv':
            return read_csv(path)
        if type(start_line) is not int or start_line < 0 or type(end_line) is not int:
            raise ValueError('行号必须是整数，start_line 至少为 0。')
        lines = path.read_text(encoding='utf-8-sig').splitlines()
        start = max(start_line - 1, 0)
        stop = None if end_line < 0 else end_line
        return '\n'.join(f'{index:>4} | {line}' for index, line in enumerate(lines[start:stop], start + 1))

    def read_image(self, file_path, query):
        path = self.resolve_path(file_path)
        mime = IMAGE_TYPES.get(path.suffix.casefold())
        if not mime:
            raise ValueError('read_image 支持 PNG、JPEG、WebP 和 GIF。')
        model, base_url, headers = configured_model(self.client, 'VISION')
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        parts = [{'type': 'text', 'text': query},
                 {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{encoded}'}}]
        body = {'model': model, 'messages': [{'role': 'user', 'content': parts}], 'max_tokens': 1024}
        response = request_json(f'{base_url}/chat/completions', method='POST', body=body, headers=headers, attempts=3)
        choices = response.get('choices') if isinstance(response, dict) else None
        content = choices[0]['message'].get('content') if choices else None
        if not isinstance(content, str) or not content.strip():
            raise ApiError('视觉模型没有返回可显示的结果。')
        return content

    def unzip_file(self, zip_path, extract_to=None):
        path = self.resolve_path(zip_path)
        destination = self.resolve_path(extract_to if extract_to is not None else path.with_suffix(''))
        if destination.exists():
            raise ValueError('请选择一个尚未存在的解压目录。')
        try:
            with ZipFile(path) as archive:
                entries = [(entry, archive_path(entry)) for entry in archive.infolist()]
                for _, relative in entries:
                    self.resolve_path(destination / relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                stage = self.resolve_path(destination.parent / f'.extract-{uuid4().hex}')
                stage.mkdir(mode=0o777 if os.name == 'nt' else 0o700)
                try:
                    for entry, relative in entries:
                        output = stage / relative
                        if entry.is_dir():
                            output.mkdir(parents=True, exist_ok=True)
                            continue
                        output.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(entry) as source, output.open('xb') as stream:
                            shutil.copyfileobj(source, stream)
                    stage.rename(destination)
                finally:
                    if stage.exists() and stage.resolve() == stage:
                        shutil.rmtree(stage)
        except (BadZipFile, RuntimeError) as exc:
            raise ValueError(f'无法解压 ZIP：{exc}') from exc

        names = [entry.filename for entry, _ in entries]
        summary = [f'Extracted {len(names)} entries to {destination.relative_to(self.root)}/',
                   *(f'- {name}' for name in names[:20])]
        if len(names) > 20:
            summary.append(f'... and {len(names) - 20} more')
        return '\n'.join(summary)

    def delete_file(self, file_path):
        path = self.resolve_path(file_path)
        if (self.root / file_path).is_symlink() or not path.is_file():
            raise ValueError('只能删除普通文件。')
        path.unlink()
        return f'已删除文件 {path.relative_to(self.root)}。'

    def toolbox(self):
        path = {'type': 'string', 'description': 'Path within the file explorer directory.'}
        tools = [
            Tool('list_files', 'List a directory, with subdirectories first.',
                 object_schema({'path': path}, required=[]), self.list_files),
            Tool('read_file', 'Read a UTF-8 text file with line numbers, or a CSV as a Markdown table.',
                 object_schema({'file_path': path, 'start_line': {'type': 'integer', 'default': 1},
                                'end_line': {'type': 'integer', 'default': -1}}, required=['file_path']), self.read_file),
            Tool('read_image', 'Ask the configured vision model about an image.',
                 object_schema({'file_path': path, 'query': {'type': 'string'}}), self.read_image),
            Tool('unzip_file', 'Extract a ZIP into a new directory for exploration.',
                 object_schema({'zip_path': path, 'extract_to': path}, required=['zip_path']), self.unzip_file),
            Tool('delete_file', 'Delete a regular file after confirmation.',
                 object_schema({'file_path': path}), self.delete_file),
        ]
        return {tool.name: tool for tool in tools}


def archive_path(entry):
    path = PurePosixPath(entry.filename)
    if (not path.parts or path.is_absolute() or '\\' in entry.filename or '..' in path.parts
            or any(':' in part for part in path.parts) or stat.S_ISLNK(entry.external_attr >> 16)):
        raise ValueError('ZIP 中包含不支持的路径或链接。')
    return Path(*path.parts)


def read_csv(path):
    def table_row(row):
        cells = [cell.replace('|', '\\|').replace('\r\n', '<br>').replace('\n', '<br>') for cell in row]
        return '| ' + ' | '.join(cells) + ' |'

    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.reader(stream)
        header = next(rows, None)
        if header is None:
            return ''
        return '\n'.join([table_row(header), table_row(['---'] * len(header)), *(table_row(row) for row in rows)])
