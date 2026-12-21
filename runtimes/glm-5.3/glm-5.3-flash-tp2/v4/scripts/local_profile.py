#!/usr/bin/env python3
"""Generate the pack record and the `state: local` runtime profile of a pack a user made on this device.

The launcher's `./launch.sh local add|list|remove` and `start --local NAME` use this module (docs/LOCAL_PACKS.md in the
bundle); `tools/local_profile.py` in the repository runs the same code from the command line:

    local_profile.py generate --pack DIR --capabilities CAPS.json --plan PLAN.json [--name NAME] [--draft DIR] [--out ROOT]
    local_profile.py command  --record ROOT/NAME/pack.json --bin RExl3_SERVE [--host 127.0.0.1] [--port 8889]

Inputs, all written by the engine or the quantizer, never by hand:
- the pack folder, with `config.json` and, once validated, `rexl3-local-validation.json` (docs/LOCAL_VALIDATION.md);
- CAPS.json: `rexl3-serve --capabilities --model DIR` (docs/CAPABILITIES.md);
- PLAN.json: the fit the user chose, schema `rexl3.local-plan.v1`: `window` and `slots` from the planner
  (`plan::plan_from_predicted`), `nodes` (1), and `source`, a line naming where the figures came from.

`generate` always writes ROOT/NAME/pack.json, the pack record (default ROOT: $XDG_DATA_HOME/rexl3/packs). It writes
ROOT/NAME/profile.json only for a pack its family can serve and its receipt covers; otherwise the record says why
(`profile: null`, `reason`) and the command prints it. A pack is never refused: an unservable one is kept, marked, and gets
its profile once the engine serves its family and the pack is validated. Every switch of a profile carries a justification
generated from its source. `command` prints the argv that serves a generated profile.

Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import contract  # noqa: E402

PLAN_SCHEMA = "rexl3.local-plan.v1"
RECEIPT_FILE = "rexl3-local-validation.json"
RECEIPT_SCHEMA = "rexl3.local-validation.v1"
CAPABILITIES_SCHEMA = "rexl3.capabilities.v1"


class LocalProfileError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise LocalProfileError(message)


def slug(text):
    s = re.sub(r"[^a-z0-9.-]+", "-", text.lower()).strip("-.")[:64]
    need(bool(contract.SLUG.fullmatch(s or "")), "cannot make a profile name from %r: pass --name" % text)
    return s


def check_plan(plan):
    need(isinstance(plan, dict) and plan.get("schema") == PLAN_SCHEMA, "plan: schema must be %s" % PLAN_SCHEMA)
    for key in ("window", "slots", "nodes"):
        need(type(plan.get(key)) is int and plan[key] > 0, "plan: `%s` must be a positive integer" % key)
    need(isinstance(plan.get("source"), str) and plan["source"].strip(), "plan: `source` must say where the figures came from")
    need(plan["nodes"] == 1, "plan: a local profile serves one node; multi-node profiles come with the multi-node runner")


def check_capabilities(caps):
    need(isinstance(caps, dict) and caps.get("schema") == CAPABILITIES_SCHEMA, "capabilities: schema must be %s" % CAPABILITIES_SCHEMA)
    need(isinstance(caps.get("family"), str) and isinstance(caps.get("servable"), bool), "capabilities: family and servable required")
    need(isinstance(caps.get("sha256"), str) and caps["sha256"].startswith("sha256:"), "capabilities: sha256 required")


def read_receipt(pack_dir):
    path = Path(pack_dir) / RECEIPT_FILE
    if not path.is_file():
        return None, None
    raw = path.read_bytes()
    return json.loads(raw), "sha256:" + hashlib.sha256(raw).hexdigest()


def receipt_gaps(receipt, caps):
    """Why the receipt does not cover the pack for this engine's capability export, empty when it does."""
    gaps = []
    if receipt.get("schema") != RECEIPT_SCHEMA:
        gaps.append("the receipt's schema is %r, not %s" % (receipt.get("schema"), RECEIPT_SCHEMA))
    if receipt.get("family") != caps["family"]:
        gaps.append("the receipt is for family %r, the pack is family %r" % (receipt.get("family"), caps["family"]))
    elif receipt.get("capability_sha256") != caps["sha256"]:
        gaps.append("the receipt was made against capability %s, this engine exports %s: validate the pack again"
                    % (receipt.get("capability_sha256"), caps["sha256"]))
    if (receipt.get("smoke") or {}).get("passed") is not True:
        gaps.append("the receipt records no smoke run that passed")
    return gaps


def images_on(caps):
    vision = caps.get("roles", {}).get("vision")
    memory = caps.get("memory") or {}
    return bool(vision) and vision.get("tier") != "none" and memory.get("vision") is True


def make_profile(name, record, caps, plan):
    window, slots = plan["window"], plan["slots"]
    argv = ["--model", "@MODEL_DIR@"]
    why = {"--model": "the pack record's model directory (pack.json `model_dir`)"}
    if record["draft_dir"]:
        argv += ["--draft", "@DRAFT_DIR@"]
        why["--draft"] = "the pack record's draft, the one the local receipt validated"
    argv += ["--host", "@HTTP_HOST@", "--port", "@HTTP_PORT@", "--slots", str(slots), "--max-model-len", str(window),
             "--prefix-cache", "on", "--served-model-name", name]
    why.update({
        "--host": "site field http_host (loopback unless the site says otherwise)",
        "--port": "site field http_port",
        "--slots": "planner: %d slots at a %d-token window (%s)" % (slots, window, plan["source"]),
        "--max-model-len": "planner: the %d-token window the plan fits (%s)" % (window, plan["source"]),
        "--prefix-cache": "the prefix cache is always on (CONTRIBUTING.md 6.1)",
        "--served-model-name": "the pack record's name",
    })
    choice = {
        "kind": "single",
        "site_fields": ["http_host", "http_port", "model_dir", "binary_dir"],
        "argv": argv,
        "justifications": why,
        "env": {},
        "files": {},
        "capabilities": {"text": True, "sse": True, "reasoning": False, "tools": False, "images": images_on(caps),
                         "video": False, "audio": False, "json_schema": False, "prefix_cache": True},
        "readiness_timeout_s": 600,
        "http_port": 8889,
        "http_host": "127.0.0.1",
        "smoke_request": {"model": name, "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
                          "max_tokens": 256},
    }
    return {
        "schema": "rexl3.runtime-profile.v1",
        "state": "local",
        "runtime_id": name,
        "source": {"generator": contract.LOCAL_GENERATOR, "pack_record_sha256": "sha256:" + contract.canonical_digest(record)},
        "default_profile": name,
        "profiles": {name: choice},
    }


def build(pack_dir, caps, plan, name=None, draft_dir=None):
    """(record, profile or None, message). Never raises for a pack that cannot be served: the record says why."""
    check_capabilities(caps)
    check_plan(plan)
    pack_dir = Path(pack_dir).resolve()
    need((pack_dir / "config.json").is_file(), "%s: no config.json" % pack_dir)
    name = slug(name or pack_dir.name)
    receipt, receipt_sha = read_receipt(pack_dir)
    record = {
        "schema": contract.LOCAL_PACK_SCHEMA,
        "name": name,
        "model_dir": str(pack_dir),
        "draft_dir": str(Path(draft_dir).resolve()) if draft_dir else None,
        "family": caps["family"],
        "servable": caps["servable"],
        "capability_sha256": caps["sha256"],
        "target_fingerprint": receipt.get("target_fingerprint") if receipt else None,
        "receipt": None,
        "plan": {k: plan[k] for k in ("window", "slots", "nodes", "source")},
        "profile": None,
        "reason": None,
    }
    if not caps["servable"]:
        record["reason"] = caps.get("reason") or "not servable yet"
        return record, None, "%s: pack recorded, no profile: %s" % (name, record["reason"])
    if receipt is None:
        record["reason"] = "not validated yet: no %s beside the pack" % RECEIPT_FILE
        return record, None, "%s: pack recorded, no profile: %s" % (name, record["reason"])
    gaps = receipt_gaps(receipt, caps)
    if gaps:
        record["reason"] = "not validated for this engine: " + "; ".join(gaps)
        return record, None, "%s: pack recorded, no profile: %s" % (name, record["reason"])
    if draft_dir:
        need(receipt.get("draft_fingerprint"), "the receipt validated no draft; generate without --draft or validate with it")
    else:
        need(receipt.get("draft_fingerprint") is None, "the receipt validated a draft: pass it with --draft")
    record["receipt"] = {"path": str(pack_dir / RECEIPT_FILE), "sha256": receipt_sha}
    record["profile"] = "profile.json"
    profile = make_profile(name, record, caps, plan)
    contract.validate_local(profile, record)
    return record, profile, "%s: local profile written (family %s, %d slots at %d tokens, locally validated)" % (
        name, caps["family"], plan["slots"], plan["window"])


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".")
    with os.fdopen(fd, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def default_root():
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return Path(base) / "rexl3" / "packs"


def _document(value):
    """A parsed JSON document, or the path of one."""
    return value if isinstance(value, dict) else contract.load_json(value)


def generate(pack_dir, caps, plan, out_root, name=None, draft_dir=None):
    """`caps` and `plan` are the parsed documents or the paths of their files."""
    record, profile, message = build(pack_dir, _document(caps), _document(plan), name, draft_dir)
    folder = Path(out_root) / record["name"]
    if profile is None and (folder / "profile.json").exists():
        (folder / "profile.json").unlink()  # a profile the new record no longer backs is not left to serve
    write_json(folder / "pack.json", record)
    if profile is not None:
        write_json(folder / "profile.json", profile)
    return record, profile, message


def command(record_path, binary, host="127.0.0.1", port=8889):
    record = contract.load_json(record_path)
    need(record.get("profile"), "%s: %s" % (record.get("name"), record.get("reason") or "no profile"))
    profile = contract.load_json(Path(record_path).parent / record["profile"])
    contract.validate_local(profile, record)
    subs = {"@MODEL_DIR@": record["model_dir"], "@HTTP_HOST@": host, "@HTTP_PORT@": str(port)}
    if record.get("draft_dir"):
        subs["@DRAFT_DIR@"] = record["draft_dir"]
    return [str(binary)] + contract.render_argv(profile, profile["default_profile"], subs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--pack", required=True)
    g.add_argument("--capabilities", required=True)
    g.add_argument("--plan", required=True)
    g.add_argument("--name")
    g.add_argument("--draft")
    g.add_argument("--out", default=None)
    c = sub.add_parser("command")
    c.add_argument("--record", required=True)
    c.add_argument("--bin", required=True)
    c.add_argument("--host", default="127.0.0.1")
    c.add_argument("--port", type=int, default=8889)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "generate":
            _, _, message = generate(a.pack, a.capabilities, a.plan, a.out or default_root(), a.name, a.draft)
            print(message)
        else:
            print(json.dumps(command(a.record, a.bin, a.host, a.port)))
    except (LocalProfileError, contract.ContractError, OSError, ValueError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
