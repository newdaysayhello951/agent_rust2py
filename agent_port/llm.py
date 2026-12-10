import json
import os
from urllib.parse import urlsplit

from .http import ApiError, open_http, request_json

ZHIPU_BASE_URL = 'https://open.bigmodel.cn/api/paas/v4'
ZHIPU_MODEL = 'glm-4-flash-250414'
SDU_MODEL = 'SDU-AI/DeepSeek-V4-Flash'


class ChatClient:
    def __init__(self, model=None, *, base_url=None, api_key=None):
        self.base_url = (base_url or os.getenv('SDU_BASE_URL') or os.getenv('ZHIPU_BASE_URL')
                         or os.getenv('OPENAI_BASE_URL') or ZHIPU_BASE_URL).rstrip('/')
        hostname = urlsplit(self.base_url).hostname
        self.is_sdu = hostname == 'xplt.sdu.edu.cn'
        self.is_zhipu = hostname in {'open.bigmodel.cn', 'api.z.ai'}
        if self.is_sdu:
            default_model, key_name = SDU_MODEL, 'SDU_API_KEY'
        elif self.is_zhipu:
            default_model, key_name = ZHIPU_MODEL, 'ZHIPU_API_KEY'
        else:
            default_model, key_name = 'openai/gpt-4.1-mini', 'OPENAI_API_KEY'
        self.model = model or os.getenv('AGENT_MODEL') or default_model
        key = api_key if api_key is not None else os.getenv(key_name)
        if not key:
            raise ValueError(f'在 .env 中设置 {key_name} 后重试。')
        self.headers = {'Authorization': f'Bearer {key}'}

    def _payload(self, messages):
        payload = {'model': self.model, 'messages': messages}
        if self.is_zhipu:
            payload.update(max_tokens=4096, temperature=0.7)
        return payload

    def complete(self, messages, *, response_format=None, tools=(), max_tokens=None):
        payload = self._payload(messages)
        if max_tokens is not None:
            payload['max_tokens'] = max_tokens
        if tools:
            payload['tools'] = list(tools)
        if response_format is not None:
            payload['response_format'] = response_format
            if (self.is_zhipu or self.is_sdu) and response_format['type'] == 'json_schema':
                schema = response_format['json_schema']['schema']
                instruction = f'只输出符合此 JSON Schema 的 JSON 对象：{json.dumps(schema, ensure_ascii=False)}'
                if messages and messages[0]['role'] == 'system':
                    system = {**messages[0], 'content': f"{messages[0]['content']}\n{instruction}"}
                    payload['messages'] = [system, *messages[1:]]
                else:
                    payload['messages'] = [{'role': 'system', 'content': instruction}, *messages]
                payload['response_format'] = {'type': 'json_object'}
        data = request_json(f'{self.base_url}/chat/completions', method='POST',
                            body=payload, headers=self.headers, attempts=3)
        choices = data.get('choices') if isinstance(data, dict) else None
        if not choices:
            raise ApiError('模型响应没有 choices。')
        return choices[0]['message'], data.get('usage') or {}

    def stream(self, messages):
        payload = {**self._payload(messages), 'stream': True}
        with open_http(f'{self.base_url}/chat/completions', method='POST',
                       body=payload, headers=self.headers, attempts=3) as response:
            for raw in response:
                line = raw.decode('utf-8').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    return
                packet = json.loads(data)
                if packet.get('error'):
                    raise ApiError(str(packet['error']))
                for choice in packet.get('choices', []):
                    if content := choice.get('delta', {}).get('content'):
                        yield content


def messages_for(prompt, system=None):
    messages = [{'role': 'system', 'content': system}] if system else []
    return [*messages, {'role': 'user', 'content': prompt}]


def configured_model(client, prefix):
    model = os.getenv(f'{prefix}_MODEL')
    if not model:
        raise ValueError(f'在 .env 中设置 {prefix}_MODEL。')
    base_url = (os.getenv(f'{prefix}_BASE_URL') or client.base_url).rstrip('/')
    key = os.getenv(f'{prefix}_API_KEY')
    if not key and base_url == ZHIPU_BASE_URL:
        key = os.getenv('ZHIPU_API_KEY')
    if key:
        return model, base_url, {'Authorization': f'Bearer {key}'}
    if base_url == client.base_url:
        return model, base_url, client.headers
    raise ValueError(f'在 .env 中为独立的 {prefix}_BASE_URL 设置 {prefix}_API_KEY。')


def object_schema(properties, required=None):
    return {'type': 'object', 'properties': properties,
            'required': list(properties) if required is None else required, 'additionalProperties': False}


def json_format(name, schema):
    return {'type': 'json_schema', 'json_schema': {'name': name, 'strict': True, 'schema': schema}}


def parse_object(text):
    if not isinstance(text, str):
        raise ValueError('模型没有返回文本。')
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError('模型没有返回 JSON 对象。')
    return data
