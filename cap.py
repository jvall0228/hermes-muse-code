"""Tool inventory or opt-in, proposal-only Muse contract checks."""
import argparse
import json
from pathlib import Path
import secrets
import sys


def offline(m):
    from tools.registry import registry
    tools = registry.get_definitions(set(registry.get_all_tool_names()), quiet=True)
    findings = []
    report = dict(functions=len(tools) if isinstance(tools, list) else 0, failures=findings)
    if not tools or type(tools) is not list:
        findings.append('missing tool inventory')
    else:
        for index, tool in enumerate(tools):
            try:
                m.catalog([tool], None)
            except m.Block as exc:
                findings.append(f'function {index}: {exc}')
        try:
            report['catalog_bytes'] = len(m.encode(tools).encode())
            assembled = m.catalog(tools, 'auto')
            probe = m.render([{'role': 'user', 'content': 'x'}], assembled, None, False)
            framing = len(probe.encode()) - 1
            report.update(framing_bytes=framing, remaining_ascii_bytes=m.MAX_PROMPT - framing,
                          max_prompt_bytes=m.MAX_PROMPT)
        except m.Block as exc:
            findings.append(f'combined: {exc}')
    print(json.dumps(report))
    return int(bool(findings))


def tool(name, description, **fields):
    schema = dict(type='object', properties=fields, required=list(fields), additionalProperties=False)
    return dict(type='function', function=dict(name=name, description=description, parameters=schema))


def live(m, model):
    from hermes_cli.config import load_config
    m.require(not load_config().get('fallback_model'), 'live check requires a route without fallbacks')
    token = secrets.token_hex(5)
    history = [dict(role='system', content='Keep responses concise.'),
               dict(role='user', content='Remember the batch identifier ' + token),
               dict(role='assistant', content='Noted.'),
               dict(role='user', content='Output JSON with only the batch identifier under batch.')]
    schema = dict(type='object', properties={'batch': {'type': 'string'}},
                  required=['batch'], additionalProperties=False)
    tools = [tool('quote_shipment', 'Propose a shipping quote',
                  zone={'type': 'string', 'enum': ['west', 'east']}, units={'type': 'integer', 'minimum': 1},
                  options=dict(type='object', properties={'insured': {'type': 'boolean'}},
                               required=['insured'], additionalProperties=False)),
             tool('check_order', 'Find order', order={'type': 'string'})]
    client = m.Client()
    results = {}
    try:
        formatted = dict(type='json_schema', json_schema=dict(name='batch', strict=True, schema=schema))
        reply = client.create(model=model, messages=history, tools=tools,
                              tool_choice='none', response_format=formatted)
        answer = reply.choices[0].message
        results['history'] = not answer.tool_calls and m.loads(answer.content) == {'batch': token}
        checks = [('selection', 'Request an insured shipping quote for 17 units to the west zone.',
                   'auto', 'quote_shipment', dict(zone='west', units=17, options={'insured': True})),
                  ('forced', 'Check order ' + token, dict(type='function', function=dict(name='check_order')),
                   'check_order', dict(order=token))]
        for label, task, choice, name, args in checks:
            reply = client.create(model=model, messages=[dict(role='user', content=task)], tools=tools,
                                  tool_choice=choice)
            calls = reply.choices[0].message.tool_calls or []
            results[label] = (len(calls) == 1 and calls[0].function.name == name
                              and m.loads(calls[0].function.arguments) == args)
    except m.Block as exc:
        results['stopped'] = str(exc)
    finally:
        client.close()
    print(json.dumps(dict(model=model, results=results)))
    return int(len(results) != 3 or not all(v is True for v in results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('offline', '0', '1', '2'), help='numeric modes use a subscription')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from normal_test import m
    if args.mode == 'offline':
        return offline(m)
    return live(m, m.MODELS[int(args.mode)])


if __name__ == '__main__':
    raise SystemExit(main())
