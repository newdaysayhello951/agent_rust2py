import json

from .llm import json_format, messages_for, object_schema, parse_object

STRING = {'type': 'string'}
STEP = object_schema({'index': {'type': 'integer'}, 'description': STRING,
                      'tool_hint': {'type': ['string', 'null']}})
PLAN = object_schema({'goal': STRING, 'steps': {'type': 'array', 'items': STEP},
                      'difficulty': {'type': 'string', 'enum': ['Easy', 'Medium', 'Hard']},
                      'estimated_minutes': {'type': 'integer'}})


def make_plan(client, prompt, *, json_mode=False):
    system = '你是计划助手。给出目标、步骤、难度和预计分钟数。'
    response_format = json_format('action_plan', PLAN)
    if json_mode:
        system += f' 只返回符合此模式的 JSON 对象：{json.dumps(PLAN, ensure_ascii=False)}'
        response_format = {'type': 'json_object'}
    message, _ = client.complete(messages_for(prompt, system), response_format=response_format)
    plan = parse_object(message.get('content'))
    steps = plan.get('steps')
    if (not isinstance(plan.get('goal'), str) or plan.get('difficulty') not in PLAN['properties']['difficulty']['enum']
            or type(plan.get('estimated_minutes')) is not int or plan['estimated_minutes'] < 0
            or not isinstance(steps, list) or not steps):
        raise ValueError('模型返回的计划字段不符合要求。')
    for step in steps:
        if (not isinstance(step, dict) or type(step.get('index')) is not int
                or not 0 <= step['index'] <= 255 or not isinstance(step.get('description'), str)
                or (step.get('tool_hint') is not None and not isinstance(step['tool_hint'], str))):
            raise ValueError('模型返回的计划步骤不符合要求。')
    return plan
