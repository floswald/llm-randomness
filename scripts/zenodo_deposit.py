#!/usr/bin/env python3
"""Create or update the Zenodo deposits of this replication package.

The deposits, the files each one holds and where its metadata lives are declared in
zenodo/deposits.json. A file is either copied as is from the repository ("source") or
built here as a zip ("zip"). Zips are deterministic (sorted entries, fixed timestamps),
so a rebuild from unchanged inputs has the same MD5 and is not uploaded again.

Python standard library only (3.11+); runs on Linux and macOS.

Token: set ZENODO_TOKEN, or ZENODO_TOKEN_CMD to a command that prints it, e.g. with
1Password (the field label contains a colon, so `op read` cannot address it):

    export ZENODO_TOKEN_CMD="op item get <item-id> --fields 'label=Access token: LLM Randomness' --reveal"

Signing in to zenodo.org with GitHub does not give API access; the script needs a
personal access token (Zenodo > Applications > Personal access tokens, scopes
deposit:write and deposit:actions). The sandbox (--sandbox) needs its own token from
sandbox.zenodo.org, read from ZENODO_SANDBOX_TOKEN / ZENODO_SANDBOX_TOKEN_CMD.

Usage:
    python scripts/zenodo_deposit.py list                         # deposits in the config
    python scripts/zenodo_deposit.py status  [NAME ...]           # remote vs. local, changes nothing
    python scripts/zenodo_deposit.py build   [NAME ...]           # build the zips into zenodo/build/
    python scripts/zenodo_deposit.py push    [NAME ...] [--dry-run] [--prune]
    python scripts/zenodo_deposit.py pull-metadata NAME           # remote metadata -> metadata file
    python scripts/zenodo_deposit.py publish NAME                 # asks for confirmation

`push` creates a deposit that has no "id" in the config (and writes the new id back to
the config), updates the metadata, and uploads the files whose MD5 differs from the
remote copy. Remote files not in the config are only deleted with --prune. On a
published deposit, `push` opens a new version when files change. Nothing is published
except by `publish`.

In metadata files, the string {{deposit:NAME:doi}} is replaced by the (reserved) DOI of
the deposit NAME; a list entry whose placeholder cannot be resolved yet (the deposit
does not exist) is dropped with a warning.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "zenodo" / "deposits.json"
HOSTS = {False: "https://zenodo.org", True: "https://sandbox.zenodo.org"}
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
ALWAYS_EXCLUDE = [".DS_Store", "__MACOSX", "__pycache__", "*.pyc", ".pytest_cache", ".git"]
PLACEHOLDER = re.compile(r"\{\{deposit:([\w.-]+):doi\}\}")
# Zenodo's default size limit per record, in decimal bytes (measured on the sandbox: the
# upload is cut off once a record passes 50e9 bytes). The API does not report it, so a
# deposit granted more space sets "quota_bytes" in zenodo/deposits.json.
DEFAULT_QUOTA = 50 * 10**9


def log(msg: str = "") -> None:
    print(msg, file=sys.stderr, flush=True)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return str(n)


# --- config --------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text())
    cfg.setdefault("build_dir", "zenodo/build")
    for name, dep in cfg["deposits"].items():
        dep.setdefault("id", None)
        dep.setdefault("sandbox_id", None)
        dep.setdefault("files", [])
        dep["name"] = name
    return cfg


def save_ids(path: Path, name: str, key: str, value: int) -> None:
    """Write a newly created deposit id back into the config, keeping its layout."""
    raw = json.loads(path.read_text())
    raw["deposits"][name][key] = value
    path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n")


# --- local files ---------------------------------------------------------------------

def excluded(rel: str, patterns: list[str]) -> bool:
    parts = rel.split("/")
    for pat in patterns:
        if "/" in pat:
            if fnmatch.fnmatch(rel, pat) or rel.startswith(pat.rstrip("/") + "/"):
                return True
        elif any(fnmatch.fnmatch(p, pat) for p in parts):
            return True
    return False


def zip_members(spec: dict, root: Path) -> list[tuple[Path, str]]:
    """(absolute path, path inside the zip) for every file the zip spec selects."""
    base = root / spec.get("root", ".")
    prefix = spec.get("prefix", "")
    excl = ALWAYS_EXCLUDE + spec.get("exclude", [])
    out: dict[str, Path] = {}
    for inc in spec["include"]:
        hits = sorted(base.glob(inc))
        if not hits:
            (log if spec.get("allow_missing", True) else sys.exit)(
                f"  warning: '{inc}' matches nothing under {base}")
        for hit in hits:
            files = [hit] if hit.is_file() else sorted(p for p in hit.rglob("*") if p.is_file())
            for f in files:
                rel = f.relative_to(base).as_posix()
                if not excluded(rel, excl):
                    out[prefix + rel] = f
    return [(out[k], k) for k in sorted(out)]


def build_zip(target: Path, members: list[tuple[Path, str]], compress: bool) -> None:
    """Deterministic zip: sorted entries, fixed timestamps and permissions."""
    tmp = target.with_suffix(target.suffix + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    method = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(tmp, "w", compression=method, allowZip64=True) as z:
        for src, arc in members:
            info = zipfile.ZipInfo(arc, date_time=ZIP_EPOCH)
            info.compress_type = method
            info.external_attr = (0o755 if os.access(src, os.X_OK) else 0o644) << 16
            with open(src, "rb") as fin, z.open(info, "w", force_zip64=True) as fout:
                while chunk := fin.read(1 << 20):
                    fout.write(chunk)
    tmp.replace(target)


def stamp_of(members: list[tuple[Path, str]], compress: bool) -> str:
    """Fingerprint of a zip's inputs (names, sizes, mtimes), to skip unneeded rebuilds."""
    h = hashlib.sha256(f"compress={compress}".encode())
    for src, arc in members:
        st = src.stat()
        h.update(f"{arc}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


MD5_CACHE_DIR: Path | None = None  # set by main() to <build_dir>/.md5; None disables caching


def md5(path: Path) -> str:
    """MD5 of a file, cached in the build dir (never next to the file) keyed on size and mtime."""
    st = path.stat()
    if MD5_CACHE_DIR is None:
        cache = None
    else:
        cache = MD5_CACHE_DIR / hashlib.sha1(str(path.resolve()).encode()).hexdigest()
    key = f"{st.st_size}:{st.st_mtime_ns}"
    if cache is None:
        h = hashlib.md5()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 22):
                h.update(chunk)
        return h.hexdigest()
    if cache.exists():
        k, _, v = cache.read_text().strip().partition(" ")
        if k == key:
            return v
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(f"{key} {h.hexdigest()}\n")
    except OSError:
        pass
    return h.hexdigest()


def resolve_files(dep: dict, cfg: dict, root: Path, build: bool) -> list[dict]:
    """Local files of a deposit: [{name, path, exists}]. Builds zips if `build`."""
    build_dir = root / cfg["build_dir"] / dep["name"]
    out = []
    for f in dep["files"]:
        name = f.get("name")
        if "source" in f:
            p = root / f["source"]
            out.append({"name": name, "path": p, "exists": p.is_file()})
        elif "zip" in f:
            spec = f["zip"]
            target = build_dir / name
            stampfile = build_dir / f".{name}.inputs"
            if build:
                log(f"  {name}: collecting files")
                members = zip_members(spec, root)
                if not members:
                    log(f"  {name}: no input files, skipped")
                    out.append({"name": name, "path": target, "exists": False})
                    continue
                total = sum(m[0].stat().st_size for m in members)
                stamp = stamp_of(members, spec.get("compress", True))
                if target.exists() and stampfile.exists() and stampfile.read_text().strip() == stamp:
                    log(f"  {name}: up to date ({len(members)} files)")
                else:
                    log(f"  {name}: zipping {len(members)} files, {human(total)}")
                    build_zip(target, members, spec.get("compress", True))
                    stampfile.write_text(stamp + "\n")
            out.append({"name": name, "path": target, "exists": target.is_file()})
        elif "dir" in f:  # every file of a directory, uploaded individually (flat)
            d = root / f["dir"]
            excl = ALWAYS_EXCLUDE + f.get("exclude", [])
            rename = f.get("rename", {})  # e.g. {"README.md": "MODEL_CARD.md"}
            files = sorted(p for p in d.rglob("*") if p.is_file()) if d.is_dir() else []
            if not d.is_dir():
                log(f"  warning: directory {d} does not exist")
            for p in files:
                rel = p.relative_to(d).as_posix()
                if excluded(rel, excl):
                    continue
                if "/" in rel:
                    sys.exit(f"{p}: Zenodo has no folders; '{f['dir']}' must be flat "
                             f"(or exclude '{rel.split('/')[0]}')")
                out.append({"name": rename.get(rel, rel), "path": p, "exists": True})
        else:
            sys.exit(f"{dep['name']}: file entry needs 'source', 'zip' or 'dir': {f}")
    names = [o["name"] for o in out]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        sys.exit(f"{dep['name']}: duplicate file names {sorted(dupes)}")
    return out


# --- Zenodo API ----------------------------------------------------------------------

class Zenodo:
    def __init__(self, token: str, sandbox: bool, dry_run: bool = False):
        self.base = HOSTS[sandbox]
        self.token = token
        self.dry_run = dry_run

    def request(self, method: str, url: str, body=None, headers=None, length=None,
                timeout: float = 120, raise_errors: bool = False) -> dict | None:
        if not url.startswith("http"):
            url = self.base + url
        hdrs = {"Authorization": f"Bearer {self.token}", "Accept": "application/json"}
        data = None
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode()
            hdrs["Content-Type"] = "application/json"
        elif body is not None:
            data = body
            hdrs["Content-Type"] = "application/octet-stream"
            if length is not None:
                hdrs["Content-Length"] = str(length)
        hdrs.update(headers or {})
        req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    raw = r.read()
                    return json.loads(raw) if raw else None
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:2000]
                retry = e.code in (429, 502, 503, 504) and attempt < 3 and not hasattr(body, "read")
                if retry:
                    time.sleep(5 * 2 ** attempt)
                    continue
                if raise_errors:
                    raise
                sys.exit(f"Zenodo {method} {url} -> HTTP {e.code}\n{msg}")
            except urllib.error.URLError as e:
                if attempt < 3 and not hasattr(body, "read"):
                    time.sleep(5 * 2 ** attempt)
                    continue
                if raise_errors:
                    raise
                sys.exit(f"Zenodo {method} {url} failed: {e}")
        return None

    # legacy deposit API: metadata, create, versioning, bucket uploads
    def deposition(self, dep_id: int) -> dict:
        return self.request("GET", f"/api/deposit/depositions/{dep_id}")

    def create(self, metadata: dict) -> dict:
        return self.request("POST", "/api/deposit/depositions", {"metadata": metadata})

    def update_metadata(self, dep_id: int, metadata: dict) -> dict:
        return self.request("PUT", f"/api/deposit/depositions/{dep_id}", {"metadata": metadata})

    def action(self, dep_id: int, action: str) -> dict:
        return self.request("POST", f"/api/deposit/depositions/{dep_id}/actions/{action}")

    # files: list and delete through the records API (gives the checksum per key)
    def files(self, dep_id: int, published: bool) -> dict[str, dict]:
        path = f"/api/records/{dep_id}/files" if published else f"/api/records/{dep_id}/draft/files"
        res = self.request("GET", path) or {}
        return {e["key"]: e for e in res.get("entries", [])}

    def delete_file(self, dep_id: int, key: str) -> None:
        q = urllib.parse.quote(key, safe="")
        self.request("DELETE", f"/api/records/{dep_id}/draft/files/{q}")

    def upload(self, bucket: str, name: str, path: Path) -> dict:
        size = path.stat().st_size
        q = urllib.parse.quote(name, safe="")
        last_err = None
        for attempt in range(4):
            with open(path, "rb") as f:
                body = Progress(f, size, name)
                try:
                    # generous timeout: the server checksums large files before it answers
                    res = self.request("PUT", f"{bucket}/{q}", body=body, length=size,
                                        timeout=max(600, size / 2e6), raise_errors=True)
                    return res
                except (urllib.error.HTTPError, urllib.error.URLError) as e:
                    last_err = e
                    if attempt < 3:
                        log(f"\n  upload of {name} dropped ({e}); retrying from the start "
                            f"(attempt {attempt + 2}/4)")
                        time.sleep(10 * 2 ** attempt)
                finally:
                    body.done()
        sys.exit(f"Zenodo PUT {name} failed after retries: {last_err}")


class Progress:
    """File wrapper that reports upload progress while http.client reads it."""

    def __init__(self, f, size: int, label: str):
        self.f, self.size, self.label = f, size, label
        self.sent, self.t0, self.last = 0, time.time(), 0.0

    def read(self, n: int = -1) -> bytes:
        chunk = self.f.read(n)
        self.sent += len(chunk)
        now = time.time()
        if now - self.last > 2 or self.sent == self.size:
            rate = self.sent / max(now - self.t0, 1e-6)
            pct = 100 * self.sent / self.size if self.size else 100
            sys.stderr.write(f"\r    {self.label}: {pct:5.1f}% of {human(self.size)} "
                             f"({human(rate)}/s)   ")
            sys.stderr.flush()
            self.last = now
        return chunk

    def done(self) -> None:
        sys.stderr.write("\n")


def get_token(sandbox: bool) -> str:
    var = "ZENODO_SANDBOX_TOKEN" if sandbox else "ZENODO_TOKEN"
    if os.environ.get(var):
        return os.environ[var].strip()
    cmd = os.environ.get(var + "_CMD")
    if cmd:
        res = subprocess.run(shlex.split(cmd), capture_output=True, text=True)
        if res.returncode != 0 or not res.stdout.strip():
            sys.exit(f"{var}_CMD failed: {res.stderr.strip()}")
        return res.stdout.strip()
    sys.exit(f"Set {var} or {var}_CMD (see the top of {Path(__file__).name}).")


# --- metadata ------------------------------------------------------------------------

def doi_of(deposition: dict) -> str | None:
    md = deposition.get("metadata", {})
    return md.get("doi") or (md.get("prereserve_doi") or {}).get("doi") or deposition.get("doi") or None


def resolve_placeholders(obj, lookup):
    """Replace {{deposit:NAME:doi}}; drop list entries whose placeholder is unresolved."""
    if isinstance(obj, str):
        def sub(m):
            val = lookup(m.group(1))
            if val is None:
                raise LookupError(m.group(1))
            return val
        return PLACEHOLDER.sub(sub, obj)
    if isinstance(obj, dict):
        return {k: resolve_placeholders(v, lookup) for k, v in obj.items()}
    if isinstance(obj, list):
        out = []
        for item in obj:
            try:
                out.append(resolve_placeholders(item, lookup))
            except LookupError as e:
                log(f"  note: dropped a list entry, deposit '{e.args[0]}' has no DOI yet")
        return out
    return obj


def load_metadata(dep: dict, cfg: dict, root: Path, api: Zenodo | None, id_key: str) -> dict:
    md = json.loads((root / dep["metadata"]).read_text())
    md.pop("doi", None)
    md.pop("prereserve_doi", None)

    def lookup(name: str) -> str | None:
        other = cfg["deposits"].get(name)
        if other is None:
            sys.exit(f"metadata of '{dep['name']}' refers to unknown deposit '{name}'")
        if not other.get(id_key) or api is None:
            return None
        return doi_of(api.deposition(other[id_key]))

    return resolve_placeholders(md, lookup)


# --- commands ------------------------------------------------------------------------

def pick(cfg: dict, names: list[str]) -> list[dict]:
    if not names:
        return list(cfg["deposits"].values())
    unknown = [n for n in names if n not in cfg["deposits"]]
    if unknown:
        sys.exit(f"unknown deposit(s) {unknown}; known: {sorted(cfg['deposits'])}")
    return [cfg["deposits"][n] for n in names]


def check_quota(dep: dict, local: list[dict], ignore: bool) -> None:
    """Stop before uploading if the deposit's files would exceed its size limit."""
    quota = dep.get("quota_bytes", DEFAULT_QUOTA)
    total = sum(f["path"].stat().st_size for f in local if f["exists"])
    if total <= quota:
        return
    msg = (f"{dep['name']}: files total {total / 1e9:.2f} GB, above the record limit of "
           f"{quota / 1e9:.2f} GB. Ask Zenodo support for more space, then set "
           f'"quota_bytes" for this deposit in the config.')
    if ignore:
        log(f"  warning: {msg}")
    else:
        sys.exit(msg + " (--ignore-quota uploads anyway)")


def plan(local: list[dict], remote: dict[str, dict]) -> tuple[list, list, list, list]:
    upload, same, missing = [], [], []
    for f in local:
        if not f["exists"]:
            missing.append(f)
            continue
        r = remote.get(f["name"])
        local_md5 = "md5:" + md5(f["path"])
        if r and r.get("checksum") == local_md5:
            same.append(f)
        else:
            upload.append(f)
    extra = sorted(set(remote) - {f["name"] for f in local})
    return upload, same, missing, extra


def show_plan(upload, same, missing, extra, remote, prune: bool) -> None:
    for f in same:
        log(f"    =  {f['name']}  (unchanged)")
    for f in upload:
        verb = "replace" if f["name"] in remote else "upload"
        log(f"    +  {f['name']}  ({verb}, {human(f['path'].stat().st_size)})")
    for f in missing:
        log(f"    !  {f['name']}  (local file missing: {f['path']})")
    for name in extra:
        log(f"    -  {name}  ({'delete' if prune else 'remote only; --prune deletes it'})")


def cmd_list(cfg, args, root):
    for dep in cfg["deposits"].values():
        key = "sandbox_id" if args.sandbox else "id"
        print(f"{dep['name']}: id={dep.get(key) or '(not created)'}  metadata={dep['metadata']}")
        for f in dep["files"]:
            kind = "source" if "source" in f else "zip" if "zip" in f else "dir"
            print(f"    {f.get('name', f.get('dir'))}  [{kind}]")


def cmd_build(cfg, args, root):
    for dep in pick(cfg, args.names):
        log(f"{dep['name']}:")
        for f in resolve_files(dep, cfg, root, build=True):
            if f["exists"]:
                log(f"    {f['name']}  {human(f['path'].stat().st_size)}  md5:{md5(f['path'])}")


def cmd_status(cfg, args, root):
    api = Zenodo(get_token(args.sandbox), args.sandbox)
    key = "sandbox_id" if args.sandbox else "id"
    for dep in pick(cfg, args.names):
        log(f"{dep['name']}:")
        local = resolve_files(dep, cfg, root, build=args.build)
        if not dep.get(key):
            log("    not created yet; `push` creates it")
            show_plan(*plan(local, {}), {}, False)
            continue
        d = api.deposition(dep[key])
        published = d.get("submitted", False)
        log(f"    id {d['id']}, {'published' if published else 'draft'}, DOI {doi_of(d)}")
        log(f"    {d['links'].get('html')}")
        remote = api.files(dep[key], published)
        show_plan(*plan(local, remote), remote, False)


def cmd_push(cfg, args, root):
    api = Zenodo(get_token(args.sandbox), args.sandbox, args.dry_run)
    key = "sandbox_id" if args.sandbox else "id"
    deps = pick(cfg, args.names)
    # First create every missing deposit, so that each one's metadata can then refer to
    # the reserved DOIs of the others ({{deposit:NAME:doi}}), whatever their order.
    for dep in deps:
        if dep.get(key) or args.dry_run:
            continue
        local = resolve_files(dep, cfg, root, build=True)
        if any(not f["exists"] for f in local) and not args.allow_missing:
            sys.exit(f"{dep['name']}: local files are missing; build them or pass --allow-missing")
        check_quota(dep, local, args.ignore_quota)
        d = api.create(load_metadata(dep, cfg, root, api, key))
        dep[key] = d["id"]
        save_ids(args.config, dep["name"], key, d["id"])
        log(f"{dep['name']}: created deposit {d['id']} (DOI reserved: {doi_of(d)}), "
            f"id saved to {args.config.name}")

    for dep in deps:
        log(f"{dep['name']}:")
        local = resolve_files(dep, cfg, root, build=True)
        md = load_metadata(dep, cfg, root, api, key)
        check_quota(dep, local, args.ignore_quota)

        if not dep.get(key):  # only reached in a dry run
            upload, same, missing, extra = plan(local, {})
            show_plan(upload, same, missing, extra, {}, args.prune)
            if missing and not args.allow_missing:
                sys.exit("  local files are missing; build them or pass --allow-missing")
            log("    dry run: would create a new deposit")
            continue
        else:
            d = api.deposition(dep[key])
            published = d.get("submitted", False)
            if published and d["links"].get("latest_draft"):
                draft = api.request("GET", d["links"]["latest_draft"])
                if not draft.get("submitted"):  # a new version is already open: continue it
                    log(f"    continuing open new-version draft {draft['id']}")
                    d, published = draft, False
            remote = api.files(d["id"], published)
            upload, same, missing, extra = plan(local, remote)
            show_plan(upload, same, missing, extra, remote, args.prune)
            if missing and not args.allow_missing:
                sys.exit("  local files are missing; build them or pass --allow-missing")
            changes = bool(upload or (args.prune and extra))
            if args.dry_run:
                log(f"    dry run: would update metadata"
                    + (" and open a new version" if published and changes else ""))
                continue
            if published:
                if changes:
                    d = api.action(d["id"], "newversion")
                    draft_url = d["links"]["latest_draft"]
                    d = api.request("GET", draft_url)
                    # The published record's links do not reliably point to the open
                    # draft, so the config follows the latest version (draft or published).
                    dep[key] = d["id"]
                    save_ids(args.config, dep["name"], key, d["id"])
                    log(f"    opened new version draft {d['id']}, id saved to {args.config.name}")
                else:
                    api.action(d["id"], "edit")
                remote = api.files(d["id"], False)
            d = api.update_metadata(d["id"], md)
            log("    metadata updated")

        dep_id = d["id"]
        for name in extra if args.prune else []:
            log(f"    deleting {name}")
            api.delete_file(dep_id, name)
        bucket = d["links"]["bucket"]
        for f in plan(local, remote)[0]:
            if f["name"] in remote:
                api.delete_file(dep_id, f["name"])
            log(f"    uploading {f['name']}")
            api.upload(bucket, f["name"], f["path"])
            check = api.files(dep_id, False).get(f["name"], {}).get("checksum")
            want = "md5:" + md5(f["path"])
            if check != want:
                sys.exit(f"    checksum mismatch for {f['name']}: remote {check}, local {want}")
        log(f"    done: {d['links'].get('html') or d['links'].get('latest_draft_html')}")


def cmd_pull_metadata(cfg, args, root):
    api = Zenodo(get_token(args.sandbox), args.sandbox)
    key = "sandbox_id" if args.sandbox else "id"
    dep = pick(cfg, [args.name])[0]
    if not dep.get(key):
        sys.exit(f"{dep['name']} has no {key} yet")
    md = api.deposition(dep[key])["metadata"]
    for k in ("doi", "prereserve_doi"):
        md.pop(k, None)
    out = root / dep["metadata"]
    if out.exists() and not args.force:
        sys.exit(f"{out} exists; pass --force to overwrite it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(md, indent=2, ensure_ascii=False) + "\n")
    log(f"wrote {out}")


def cmd_publish(cfg, args, root):
    api = Zenodo(get_token(args.sandbox), args.sandbox)
    key = "sandbox_id" if args.sandbox else "id"
    dep = pick(cfg, [args.name])[0]
    d = api.deposition(dep[key])
    if d.get("submitted") and d["links"].get("latest_draft"):
        d = api.request("GET", d["links"]["latest_draft"])
    if d.get("submitted"):
        sys.exit("nothing to publish: no open draft")
    log(f"Publishing {d['id']} ({doi_of(d)}): {d['metadata']['title']}")
    log("A published record and its files cannot be changed or deleted afterwards.")
    if input("Type the deposit name to confirm: ").strip() != dep["name"]:
        sys.exit("aborted")
    d = api.action(d["id"], "publish")
    log(f"published: {d['links'].get('html')}  DOI {doi_of(d)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--root", type=Path, default=ROOT, help="repository root the paths are relative to")
    p.add_argument("--sandbox", action="store_true", help="use sandbox.zenodo.org (and sandbox_id)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    s = sub.add_parser("build"); s.add_argument("names", nargs="*")
    s = sub.add_parser("status"); s.add_argument("names", nargs="*")
    s.add_argument("--build", action="store_true", help="(re)build the zips before comparing")
    s = sub.add_parser("push"); s.add_argument("names", nargs="*")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--prune", action="store_true", help="delete remote files not in the config")
    s.add_argument("--allow-missing", action="store_true", help="push even if local files are missing")
    s.add_argument("--ignore-quota", action="store_true",
                   help="upload even if the files exceed the record's size limit")
    s = sub.add_parser("pull-metadata"); s.add_argument("name")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("publish"); s.add_argument("name")
    args = p.parse_args(argv)
    args.config = args.config.resolve()
    cfg = load_config(args.config)
    global MD5_CACHE_DIR
    MD5_CACHE_DIR = args.root.resolve() / cfg["build_dir"] / ".md5"
    {"list": cmd_list, "build": cmd_build, "status": cmd_status, "push": cmd_push,
     "pull-metadata": cmd_pull_metadata, "publish": cmd_publish}[args.cmd](cfg, args, args.root.resolve())


if __name__ == "__main__":
    main()
