"""Host-facing validation and strict decoding of the qualified Muse CLI format."""
import io
import json
import math
import re

from jsonschema import Draft202012Validator as Validator

from .errors import Block, require

MAX_DECISION = 64_000
NAME_PATTERN = re.compile(r'[a-zA-Z0-9_-]{1,128}')
PAYLOAD_TYPES = {
    'command_accepted': {'runtime.command.accepted'},
    'run_model_configured': {'run.model.configured'},
    'run_output_delta': {'run.output.delta'},
    'run_started': {'run.lifecycle.started'},
    'run_terminal': {'run.terminal.completed'},
    'run_usage': {'run.usage'},
    'session_run_linked': {'session.run.linked'},
    'task_lifecycle': {'task.lifecycle.' + name for name in (
        'proposed', 'accepted', 'side_effect_intent', 'started', 'status', 'completed')},
    'task_stream_linked': {'task.stream.linked'},
    'turn_input_user': {'turn.input.user'},
}
SAFE = frozenset(PAYLOAD_TYPES)


def _pairs(items):
    data = dict(items)
    require(len(data) == len(items), 'duplicate key')
    return data


def _finite(text):
    value = float(text)
    require(math.isfinite(value), 'nonfinite number')
    return value


def loads(raw):
    try:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode('utf-8')
        obj = json.loads(raw, object_pairs_hook=_pairs, parse_float=_finite, parse_constant=_finite)
        # Python JSON accepts lone escaped surrogate code points. Reject them
        # here, before an argument can fail UTF-8 encoding after validation.
        if '\\u' in raw or not raw.isascii():
            encode(obj)
        return obj
    except Block:
        raise
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise Block('invalid JSON') from exc


def encode(obj):
    try:
        text = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        text.encode('utf-8')
        return text
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise Block('invalid JSON value') from exc


def _local_schema(obj, depth=0, position='schema'):
    """Reject schema references, not property names or arbitrary literal data."""
    require(depth <= 64, 'schema nesting limit')
    if isinstance(obj, dict):
        require(all(type(k) is str for k in obj), 'non-string schema key')
        if position == 'schema':
            require(not any(k in obj for k in ('$ref', '$dynamicRef', '$recursiveRef', '$schema', '$id')),
                    'nonlocal or referenced schema')
        for name, item in obj.items():
            # Values of a property map are schemas, even for a field named 'const'.
            child = 'schema'
            if position == 'data' or (position == 'schema' and name in (
                    'const', 'enum', 'default', 'examples', 'dependentRequired')):
                child = 'data'
            elif position == 'schema' and name in ('properties', 'patternProperties', 'dependentSchemas',
                                                    '$defs', 'definitions', 'dependencies'):
                child = 'map'
            _local_schema(item, depth + 1, child)
    elif isinstance(obj, list):
        for item in obj:
            _local_schema(item, depth + 1, position)


def check_schema(schema):
    require(type(schema) is dict, 'schema object required')
    _local_schema(schema)
    schema = loads(encode(schema))
    _local_schema(schema)
    try:
        Validator.check_schema(schema)
    except Exception as exc:
        raise Block('invalid schema') from exc
    return schema


def matches(schema, value):
    try:
        return Validator(schema).is_valid(value)
    except Exception as exc:
        raise Block('schema evaluation failed') from exc


def response_schema(response_format):
    if response_format is None:
        return 'text', None
    require(type(response_format) is dict, 'format')
    fmt = response_format.get('type')
    require(fmt in ('text', 'json_object', 'json_schema'), 'format')
    if fmt != 'json_schema':
        return fmt, None
    definition = response_format.get('json_schema')
    require(type(definition) is dict, 'missing response schema')
    return fmt, check_schema(definition.get('schema'))


def _name(value):
    return type(value) is str and NAME_PATTERN.fullmatch(value) and value != 'final'


def _prepare_arguments(schema, annotate):
    """Check argument policies and mark keys evaluated in matching exact-object branches.

    Called on a validated private copy. Only descend into combinations that
    evaluate the same instance, never into property or array item schemas.
    The original branch stays intact, including its explicit constraints.
    """
    if not isinstance(schema, dict):
        return schema
    # An open branch of either kind can annotate arbitrary keys as evaluated,
    # defeating a default closure on the enclosing argument object.
    require(schema.get('unevaluatedProperties', False) is False and
            schema.get('additionalProperties', False) is False, 'unsupported open arguments')
    exact = 'const' in schema or 'enum' in schema
    # An exact value or explicit closure stops further annotations, not policy checks.
    annotate = annotate and 'unevaluatedProperties' not in schema
    descend = annotate and not exact
    for keyword in ('oneOf', 'anyOf', 'allOf'):
        if keyword in schema:
            schema[keyword] = [_prepare_arguments(item, descend) for item in schema[keyword]]
    if 'if' in schema:  # then/else have no effect without a sibling if.
        for keyword in ('if', 'then', 'else'):
            if keyword in schema:
                schema[keyword] = _prepare_arguments(schema[keyword], descend)
    for name, item in schema.get('dependentSchemas', {}).items():
        schema['dependentSchemas'][name] = _prepare_arguments(item, descend)
    if exact and annotate:
        values = [schema['const']] if 'const' in schema else schema['enum']
        keys = {key: True for value in values if isinstance(value, dict) for key in value}
        return {'allOf': [schema], 'properties': keys} if keys else schema
    return schema


def catalog(tools, choice):
    require(tools is None or (type(tools) is list and len(tools) <= 128), 'tool limit')
    menu = {}
    for tool in tools or ():
        require(type(tool) is dict and tool.get('type') == 'function', 'functions only')
        definition = tool.get('function')
        require(type(definition) is dict, 'missing function')
        name = definition.get('name')
        require(_name(name) and name not in menu, 'invalid name')
        description = definition.get('description', '')
        require(type(description) is str, 'invalid description')
        schema = definition.get('parameters', {'type': 'object', 'properties': {}})
        require(type(schema) is dict and schema.get('type') == 'object', 'object schema required')
        schema = check_schema(schema)
        # Close the argument object *after* evaluating composition. A root
        # additionalProperties:false would forbid fields declared in a branch.
        # An exact-object enum/const already forbids unlisted values. These
        # keywords do not annotate properties, so closing them again can
        # incorrectly exclude every nonempty object in the enumeration.
        if not schema.keys() & {'additionalProperties', 'enum', 'const'}:
            composed = any(k in schema for k in ('oneOf', 'allOf', 'anyOf', 'if', 'dependentSchemas'))
            schema = _prepare_arguments(schema, annotate=composed)
            if composed:
                schema = dict(schema, unevaluatedProperties=False)
            else:
                schema = dict(schema, additionalProperties=False)
        menu[name] = dict(description=description, parameters=schema)
    if choice == 'none':
        return {}
    if isinstance(choice, dict):
        function = choice.get('function')
        require(choice.get('type') == 'function' and type(function) is dict, 'unoffered function')
        name = function.get('name')
        require(type(name) is str and name in menu, 'unoffered function')
        return {name: menu[name]}
    require(choice in (None, 'auto', 'required') and (choice != 'required' or menu), 'tool choice')
    return menu


def decode(raw, menu):
    require(type(raw) is str, 'decision type')
    try:
        require(len(raw.encode('utf-8')) <= MAX_DECISION, 'decision size')
    except UnicodeError as exc:
        raise Block('invalid UTF-8 decision') from exc
    data = loads(raw)
    require(type(data) is dict and set(data) == {'kind', 'answer'} and type(data['answer']) is str,
            'decision shape')
    name, text = data['kind'], data['answer']
    if name == 'final':
        require(text.strip(), 'empty answer')
        return name, text
    require(type(name) is str and name in menu, 'unoffered tool')
    args = loads(text)
    require(type(args) is dict and matches(menu[name]['parameters'], args), 'invalid arguments')
    return name, args


def validate(messages):
    require(type(messages) is list and messages, 'missing transcript')
    seen, pending = set(), set()
    has_user = False
    for msg in messages:
        require(type(msg) is dict and msg.get('role') in ('system', 'developer', 'user', 'assistant', 'tool'),
                'role')
        role, text, calls = msg['role'], msg.get('content'), msg.get('tool_calls')
        require(calls is None or (role == 'assistant' and type(calls) is list), 'unexpected call')
        if isinstance(text, list):
            require(all(type(p) is dict and p.get('type') == 'text' and type(p.get('text')) is str
                        for p in text), 'text only')
            text = ''.join(p['text'] for p in text)
        require(type(text) is str or (calls and text is None), 'invalid content')
        if role == 'user' and text.strip():
            has_user = True
        if role == 'tool':
            cid = msg.get('tool_call_id')
            require(type(cid) is str and cid in pending, 'orphan result')
            pending.remove(cid)
            continue
        require(not pending, 'missing result')
        if calls:
            require(has_user, 'unexpected call')
            for call in calls:
                require(type(call) is dict and call.get('type') == 'function', 'bad history')
                cid, function = call.get('id'), call.get('function')
                require(type(cid) is str and cid.strip() and cid not in seen and type(function) is dict
                        and _name(function.get('name')) and type(function.get('arguments')) is str
                        and type(loads(function['arguments'])) is dict, 'bad history')
                seen.add(cid)
                pending.add(cid)
    require(has_user and not pending, 'incomplete transcript')


def _usage(row, model):
    counts = dict(calls=1, completed_calls=1, failed_calls=0, cancelled_calls=0)
    require(all(type(row.get(k)) is int and row[k] == v for k, v in counts.items()), 'Muse call count')
    models = row.get('models')
    require(type(models) is list and len(models) == 1 and type(models[0]) is dict and
            models[0].get('model') == model and type(models[0].get('calls')) is int
            and models[0]['calls'] == 1, 'Muse usage route')
    return models[0]


def events(rows, model, *, request=None):
    """Only release a completed, route-bound decision after the entire stream passed."""
    command = None
    configured = False
    usage = None
    answer = None
    for row in rows:
        require(type(row) is dict and type(row.get('kind')) is str and row['kind'] in SAFE,
                'unexpected Muse event')
        current = row.get('command_id')
        require(type(current) is str and current and (command is None or command == current), 'command mismatch')
        command = current
        require(answer is None, 'event after completion')
        if row['kind'] == 'run_model_configured':
            require(not configured and row.get('model_id') == model and row.get('provider_id') == 'meta',
                    'route mismatch')
            configured = True
        elif row['kind'] == 'run_usage':
            require(configured and usage is None, 'unexpected usage')
            usage = _usage(row, model)
        elif row['kind'] == 'run_terminal':
            require(configured and row.get('terminal') == 'completed' and type(row.get('text')) is str,
                    'not completed')
            answer = row['text']
    require(answer is not None, 'missing completion')
    if request is not None:
        require(usage is not None, 'missing Muse usage')
        request.usage = usage
    return answer


def payloads(raw):
    # Byte split on LF only; Unicode line separators inside valid JSON strings
    # are data. Don't materialize lists of all events, particularly deltas.
    for line in io.BytesIO(raw):
        if not line.strip():
            continue
        envelope = loads(line)
        require(type(envelope) is dict, 'invalid Muse envelope')
        payload = envelope.get('payload')
        tag = envelope.get('payload_type')
        require(type(payload) is dict and type(payload.get('kind')) is str and type(tag) is str
                and tag in PAYLOAD_TYPES.get(payload['kind'], ()), 'unexpected Muse event')
        yield payload
