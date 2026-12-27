"""Terminal provider validation / process errors, including through native MoA."""


class Block(ValueError):
    """Terminal local rejection of the request or the entire CLI response."""

    hermes_muse_moa_abort = 'muse-moa/v1'
    muse_no_automatic_replay = True


def require(ok, reason):
    if not ok:
        raise Block(reason)
