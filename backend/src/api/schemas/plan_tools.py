"""Narrow agent-facing schemas; runtime plans retain compatible API decoding."""
from copy import deepcopy
import json


def required_property(value):
    value = deepcopy(value)
    alternatives = [item for item in value.get('anyOf', []) if item.get('type') != 'null']
    if len(alternatives) == 1:
        value = {**value, **alternatives[0]}
        value.pop('anyOf', None)
    value.pop('default', None)
    if value.get('type') == 'array':
        value['minItems'] = 1
    if value.get('type') == 'object':
        value['minProperties'] = 1
    return value


def agent_batch_schema(batch_model):
    schema = deepcopy(batch_model.model_json_schema())
    definitions = schema['$defs']
    plan = definitions['SearchPlan']
    common = {'label', 'mode', 'scope', 'scope_pool_id', 'parent_pool_id', 'video_ids', 'top_k', 'model_key'}
    visual = {'query', 'visual_queries', 'query_weights', 'operation', 'pool_k'}
    fields = {
        'semantic': visual | {'object_conditions'},
        'hierarchical': visual | {'direction', 'source_queries', 'source_weights', 'source_query_weights',
            'visual_weight', 'sequence_top_k', 'ocr_filter', 'ocr_match', 'object_conditions', 'context_temperature'},
        'ocr': {'query', 'ocr_match'},
        'asr': {'query'}, 'shot': {'query'}, 'caption': {'query'},
        'temporal': {'query', 'duration_limit', 'image_event_indices', 'pool_k'},
        'object': {'object_conditions'},
        'similarity': {'reference_video', 'reference_frame'},
        'color': {'color_cells'},
        'pipeline': {'query', 'direction', 'steps'},
    }
    required = {'ocr': ['query'], 'asr': ['query'], 'shot': ['query'], 'caption': ['query'], 'temporal': ['query'],
                'object': ['object_conditions'], 'similarity': ['reference_video', 'reference_frame'],
                'color': ['color_cells'], 'pipeline': ['direction', 'steps']}
    branches = []
    for mode, names in fields.items():
        properties = {name: deepcopy(value) for name, value in plan['properties'].items() if name in common | names}
        properties['mode'] = {'type': 'string', 'const': mode}
        for name in required.get(mode, []):
            properties[name] = required_property(properties[name])
        branch = dict(type='object', title=f'{mode} plan', properties=properties,
                      required=['mode', *required.get(mode, [])], additionalProperties=False)
        if mode == 'semantic':
            branch['anyOf'] = [
                {'required': ['query'], 'properties': {'query': {'type': 'string', 'minLength': 1}}},
                {'required': ['visual_queries'], 'properties': {'visual_queries': {'type': 'array'}}}]
        if mode == 'hierarchical':
            branch['anyOf'] = [
                {'required': ['query'], 'properties': {'query': {'type': 'string', 'minLength': 1}}},
                {'required': ['source_queries', 'visual_queries'],
                 'properties': {'source_queries': {'type': 'object', 'minProperties': 1}, 'visual_queries': {'type': 'array'}}}]
        branches.append(branch)
    definitions['SearchPlan'] = {'oneOf': branches}

    step = definitions['RetrievalStep']
    action_fields = {
        'load': {'pool_id'},
        'retrieve': {'source', 'queries', 'query_weights', 'object_conditions', 'ocr_match', 'limit'},
        'map': set(), 'attach_context': {'sources'},
        'filter': {'source', 'queries', 'object_conditions', 'ocr_match'},
        'score': {'source', 'queries', 'query_weights', 'source_queries', 'source_weights',
                  'source_query_weights', 'temperature', 'score_field'},
        'fuse': {'weights', 'score_field'}, 'combine': {'method', 'weights'},
        'rank': {'score_field'}, 'select': {'limit', 'threshold', 'score_field'}, 'rerank': {'queries'},
    }
    step_branches = []
    for action, names in action_fields.items():
        fields = {'id', 'action'} | names | ({'inputs'} if action not in ('load', 'retrieve') else set())
        properties = {name: deepcopy(value) for name, value in step['properties'].items() if name in fields}
        properties['action'] = {'type': 'string', 'const': action}
        required = ['id', 'action'] + (['inputs'] if 'inputs' in fields else [])
        required += {'load': ['pool_id'], 'retrieve': ['source', 'limit'], 'filter': ['source'],
                     'score': ['source'], 'attach_context': ['sources'], 'fuse': ['weights'],
                     'rank': ['score_field'], 'rerank': ['queries']}.get(action, [])
        sources = {'retrieve': ['visual', 'shot', 'asr', 'caption', 'ocr', 'object'],
                   'filter': ['ocr', 'object'], 'score': ['visual', 'context']}.get(action, [None])
        for source in sources:
            selected = deepcopy(properties)
            needed = list(required)
            if source is not None:
                selected['source'] = {'type': 'string', 'const': source}
                if source == 'object':
                    for name in ('queries', 'query_weights', 'ocr_match'):
                        selected.pop(name, None)
                    needed.append('object_conditions')
                elif source == 'context':
                    for name in ('queries', 'query_weights'):
                        selected.pop(name, None)
                    needed.append('source_queries')
                    selected['score_field']['default'] = 'context_score'
                else:
                    for name in ('object_conditions', 'source_queries', 'source_weights', 'source_query_weights', 'temperature'):
                        selected.pop(name, None)
                    if source == 'ocr':
                        selected.pop('query_weights', None)
                        selected['queries']['maxItems'] = 1
                    else:
                        selected.pop('ocr_match', None)
                    if source != 'visual':
                        needed.append('queries')
            if action == 'fuse':
                selected['score_field']['default'] = 'final_score'
            for name in needed:
                selected[name] = required_property(selected[name])
            branch = dict(type='object', title=f'{action} {source or ""} step'.replace('  ', ' '),
                          properties=selected, required=needed, additionalProperties=False)
            if action == 'select':
                branch['anyOf'] = [{'required': ['limit']}, {'required': ['threshold', 'score_field']}]
            step_branches.append(branch)
    definitions['RetrievalStep'] = {'oneOf': step_branches}
    # Common descriptions appear once in the tool context, not once per mode.
    shared = {}
    for branch in [*branches, *step_branches]:
        for name, value in branch['properties'].items():
            encoded = json.dumps(value, sort_keys=True)
            if len(encoded) < 180 or name in ('mode', 'action', 'source'):
                continue
            if encoded not in shared:
                reference = f'Parameter_{name}_{len(shared)}'
                definitions[reference] = value
                shared[encoded] = reference
            branch['properties'][name] = {'$ref': f"#/$defs/{shared[encoded]}"}
    return schema
