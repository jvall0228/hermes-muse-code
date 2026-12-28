"""Narrow recovery hook for Muse failures crossing Hermes's virtual MoA route.

Only examine a provider-defined class marker, never error text, bodies, tools,
or prompts. Do not import/register another copy of the provider in the gateway.
"""


def classify(*, provider=None, error=None, **_):
    if provider != 'moa' or getattr(type(error), 'hermes_muse_moa_abort', None) != 'muse-moa/v1':
        return None
    return dict(reason='format_error', retryable=False, should_fallback=False,
                should_rotate_credential=False, should_compress=False,
                error_context={'interrupted': True, 'muse_no_automatic_replay': True})


def register(ctx):
    ctx.register_hook('transform_api_error_classification', classify)
