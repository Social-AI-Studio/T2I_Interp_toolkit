from __future__ import annotations

import tokenize
from io import BytesIO
from pathlib import Path

from .paths import SCRIPTS_DIR, dump

TAGGED_FILES = {
    "SHARED_PROTOCOL": "protocol.py",
    "SHARED_OPS": "ops.py",
    "DREAMREADER_IMPL": "dreamreader.py",
    "NNSIGHT_IMPL": "nnsight_impl.py",
    "CAA_SETUP": "caa.py",
}


def python_loc_source(source: str) -> int:
    n = 0
    prev_nl = True
    try:
        tokens = tokenize.tokenize(BytesIO(source.encode("utf-8")).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                continue
            if tok.type in (tokenize.NL, tokenize.NEWLINE, tokenize.ENCODING, tokenize.ENDMARKER):
                if tok.type in (tokenize.NL, tokenize.NEWLINE):
                    prev_nl = True
                continue
            if prev_nl:
                n += 1
                prev_nl = False
    except tokenize.TokenError:
        n = sum(1 for line in source.splitlines() if line.strip() and not line.strip().startswith("#"))
    return n


def python_loc_file(path: Path) -> int:
    return python_loc_source(path.read_text())


def count_loc() -> dict:
    tagged = {tag: (SCRIPTS_DIR / fname).read_text() for tag, fname in TAGGED_FILES.items()}
    shared = tagged["SHARED_PROTOCOL"] + "\n" + tagged["SHARED_OPS"]
    nn_src = tagged["NNSIGHT_IMPL"] + "\n" + shared
    dr_src = tagged["DREAMREADER_IMPL"] + "\n" + shared
    loc = {
        "rules": "nonblank noncomment Python via tokenize on extracted scripts; library internals excluded",
        "sources": {tag: str(SCRIPTS_DIR / fname) for tag, fname in TAGGED_FILES.items()},
        "nnsight_python": {
            "files": {
                "nnsight_impl.py": python_loc_source(tagged["NNSIGHT_IMPL"]),
                "protocol.py": python_loc_source(tagged["SHARED_PROTOCOL"]),
                "ops.py": python_loc_source(tagged["SHARED_OPS"]),
            },
            "total": python_loc_source(nn_src),
        },
        "dreamreader_python": {
            "files": {
                "dreamreader.py": python_loc_source(tagged["DREAMREADER_IMPL"]),
                "protocol.py": python_loc_source(tagged["SHARED_PROTOCOL"]),
                "ops.py": python_loc_source(tagged["SHARED_OPS"]),
            },
            "total": python_loc_source(dr_src),
        },
        "setup_python": {
            "files": {"caa.py": python_loc_source(tagged["CAA_SETUP"])},
            "total": python_loc_source(tagged["CAA_SETUP"]),
        },
        "nnsight_impl_only": python_loc_source(tagged["NNSIGHT_IMPL"]),
        "dreamreader_impl_only": python_loc_source(tagged["DREAMREADER_IMPL"]),
        "nnsight_custom_config_loc": 0,
        "dreamreader_custom_config_loc": 0,
        "note": "Both implementations share protocol.py and ops.py. NNsight prep is local to nnsight_impl.py. CAA direction estimation is in caa.py via t2i_interp.linear_steering.CAA.",
    }
    dump("loc.json", loc)
    return loc
