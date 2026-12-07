"""Verify an off-host paper image and optionally load it without activating it."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import stat
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paper_candidate_drill import IMAGE, SYNTHETIC
from scripts.recovery_bundle import REQUIRED, REVISION
from scripts.paper_storage_capacity import GIB, RUN_RESERVE

REPOSITORY = "johnfaf/hyperliquid-trading-bot"
WORKFLOW = REPOSITORY + "/.github/workflows/paper-candidate-image.yml"
BACKUP = Path("/srv/hyperliquid-bot/rollbacks")
ACTIVE = Path("/srv/hyperliquid-bot/paper")
DOCKER = ("/usr/bin/docker", "--host", "unix:///var/run/docker.sock")
SHA256 = re.compile(r"[a-f0-9]{64}")
PROOF = "paper-image-proof.json"
MAX_PROOF_BYTES = 16384
MAX_IMAGE_BYTES = 12 * GIB
IMPORT_MARGIN = GIB // 2
IMPORT_OPERATING_RESERVE = 4 * GIB
OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"


def read_proof(path, revision, *, expected_sha=None):
    with path.open("rb") as source:
        raw = source.read(MAX_PROOF_BYTES + 1)
    digest = sha256(raw).hexdigest()
    if len(raw) > MAX_PROOF_BYTES or (expected_sha is not None and digest != expected_sha):
        raise ValueError("image receipt does not match the pinned SHA-256 or exceeds its size limit")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("invalid candidate receipt")
    dashboard = data.get("restored_dashboard") or {}
    ledgers = data.get("verified_ledgers")
    if (type(data.get("version")) is not int or data["version"] != 1
            or data.get("evidence_class") != SYNTHETIC or data.get("source_revision") != revision
            or not IMAGE.fullmatch(str(data.get("image_id", "")))
            or data.get("actual_trading_data_used") is not False or data.get("live_approved") is not False
            or not isinstance(ledgers, list) or sorted(ledgers) != sorted(REQUIRED)
            or not isinstance(dashboard, dict) or dashboard.get("passed") is not True
            or dashboard.get("revision") != revision or dashboard.get("worker_started") is not False
            or dashboard.get("image_id") != data["image_id"]
            or dashboard.get("broker_connectivity_tested") is not False or dashboard.get("live_approved") is not False
            or data.get("archive") != f"paper-image-{revision}.tar.gz"
            or not SHA256.fullmatch(str(data.get("archive_sha256", "")))
            or any(type(data.get(key)) is not int or not 0 < data[key] <= MAX_IMAGE_BYTES
                   for key in ("archive_bytes", "image_bytes"))):
        raise ValueError("candidate receipt is not a complete synthetic restore for this revision")
    return data, digest


def check_archive(source, proof):
    if os.fstat(source.fileno()).st_size != proof["archive_bytes"]:
        raise ValueError("image archive length differs from the verified receipt")
    if file_digest(source, "sha256").hexdigest() != proof["archive_sha256"]:
        raise ValueError("image archive differs from the verified receipt")
    source.seek(0)
    checked, blobs, small, members, total = {}, {}, {}, set(), 0
    config_sha = proof["image_id"].split(":", 1)[1]
    configs = {f"{config_sha}.json", f"blobs/sha256/{config_sha}"}
    with tarfile.open(fileobj=source, mode="r|gz") as tar:
        for member in tar:
            key = member.name
            path = PurePosixPath(key)
            # Docker loads archive tags too; don't hand it an archive that could replace any.
            if (key in members or len(members) >= 10000 or path.is_absolute() or ".." in path.parts
                    or not (member.isdir() or member.isreg())):
                raise ValueError("unexpected member in the Docker export")
            members.add(key)
            total += member.size
            if total > 2 * proof["image_bytes"] + IMPORT_MARGIN:
                raise ValueError("expanded archive exceeds its import budget")
            if key in configs or key in {"manifest.json", "repositories", "index.json"}:
                if not member.isreg() or member.size > MAX_PROOF_BYTES:
                    raise ValueError("invalid Docker archive metadata size")
                raw = tar.extractfile(member).read()
                if key in configs:
                    blobs[key] = sha256(raw).hexdigest()
                    checked["image_config"] = json.loads(raw)
                else:
                    checked[key] = json.loads(raw)
            elif member.isreg() and member.size <= MAX_PROOF_BYTES and re.fullmatch(r"blobs/sha256/[a-f0-9]{64}", key):
                if len(small) >= 64:
                    raise ValueError("too many OCI metadata candidates")
                small[key] = tar.extractfile(member).read()
    manifest = checked.get("manifest.json")
    if not isinstance(manifest, list) or len(manifest) != 1 or not isinstance(manifest[0], dict):
        raise ValueError("expected exactly one image in the archive")
    image = manifest[0]
    if (image.get("RepoTags") not in (None, []) or checked.get("repositories") not in (None, {})
            or blobs.get(image.get("Config")) != config_sha):
        raise ValueError("candidate export must be untagged and match the attested image ID")
    index = checked.get("index.json")
    aliases = [proof["image_id"]]
    if index is not None:
        refs = index.get("manifests") if isinstance(index, dict) else None
        if (not isinstance(refs, list) or len(refs) != 1 or not isinstance(refs[0], dict)
                or refs[0].get("annotations") or index.get("annotations")):
            raise ValueError("candidate OCI export must contain one unnamed manifest")
        manifest_id = refs[0].get("digest")
        if refs[0].get("mediaType")!=OCI_MANIFEST or not IMAGE.fullmatch(str(manifest_id)):
            raise ValueError("unknown OCI manifest identity")
        raw = small.get("blobs/sha256/"+manifest_id[7:])
        if raw is None or len(raw)!=refs[0].get("size") or sha256(raw).hexdigest()!=manifest_id[7:]:
            raise ValueError("OCI manifest does not match its descriptor")
        oci = json.loads(raw)
        if (oci.get("config",{}).get("digest")!=proof["image_id"] or oci.get("annotations")
                or ["blobs/sha256/"+layer["digest"][7:] for layer in oci["layers"]]!=image.get("Layers")):
            raise ValueError("OCI manifest is not the attested config and layer sequence")
        aliases.append(manifest_id)
    source.seek(0)
    return {"aliases":aliases,"layers":checked["image_config"].get("rootfs",{}).get("diff_ids")}


def verify_offhost(directory, revision, *, run=subprocess.run):
    receipt = directory / PROOF
    proof, digest = read_proof(receipt, revision)
    archive = directory / proof["archive"]
    for artifact in (receipt, archive):
        run(["gh", "attestation", "verify", str(artifact), "--repo", REPOSITORY,
             "--signer-workflow", WORKFLOW, "--source-ref", "refs/heads/main", "--source-digest", revision],
            check=True, timeout=300, stdout=sys.stderr)
    with archive.open("rb") as source:
        check_archive(source, proof)
    return {"revision": revision, "proof_sha256": digest, "archive_sha256": proof["archive_sha256"],
            "image_id": proof["image_id"], "archive_bytes": proof["archive_bytes"], "image_bytes": proof["image_bytes"]}


def server_paths(directory):
    directory, backup = directory.absolute(), BACKUP.resolve(strict=True)
    if (not hasattr(os, "geteuid") or os.geteuid() != 0 or backup != BACKUP
            or directory.parent != backup or directory.is_symlink()
            or directory.resolve(strict=True) != directory or not BACKUP.is_mount()
            or backup.stat().st_dev == ACTIVE.stat().st_dev):
        raise ValueError("use a root-owned intake directory on the separate backup mount")
    require_private(backup, directory=True)
    require_private(directory, directory=True)
    return directory


def require_private(path, *, directory=False):
    entry = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if entry.st_uid != 0 or entry.st_mode & 0o077 or not kind(entry.st_mode):
        raise ValueError("intake paths must be private regular files or directories owned by root")


def disk_plan(docker_root, containerd, active, proof, *, usage=disk_usage):
    # A no-sharing estimate: keep room for packed layers, expanded layers and Docker scratch.
    image = max(proof["image_bytes"], proof["archive_bytes"])
    required = IMPORT_OPERATING_RESERVE + 2 * image + IMPORT_MARGIN
    disks = {"docker": usage(docker_root).free, "active_book": usage(active).free}
    if containerd.exists():
        disks["containerd"] = usage(containerd).free
    floors = {key: RUN_RESERVE if key == "active_book" else required for key in disks}
    return {"free_bytes": disks, "required_bytes": floors,
            "allowed": all(free >= floors[key] for key, free in disks.items())}


def local_docker(command, **kwargs):
    env = {key: val for key, val in os.environ.items() if not key.startswith("DOCKER_")}
    return subprocess.run([*DOCKER, *command[1:]], env=env, **kwargs)


def inspect_bound(image, proof, binding, run):
    try:
        result = run(["docker","image","inspect",image],check=True,capture_output=True,text=True,timeout=20)
    except subprocess.CalledProcessError:
        return None
    meta, = json.loads(result.stdout)
    c = meta["Config"]
    actual = meta.get("Id")
    if (actual not in binding["aliases"] or meta.get("Os")!="linux" or meta.get("Architecture")!="amd64"
            or c.get("User")!="bot" or (c.get("Labels") or {}).get("org.opencontainers.image.revision")!=proof["source_revision"]
            or type(meta.get("Size")) is not int or not 0 < meta["Size"] <= 2*proof["image_bytes"]+IMPORT_MARGIN
            or (binding["layers"] is not None and meta.get("RootFS",{}).get("Layers")!=binding["layers"])
            or (actual!=proof["image_id"] and meta.get("Descriptor",{}).get("digest")!=actual)):
        raise ValueError("Docker did not return the attested image, platform and layer sequence")
    return actual


def prepare(directory, revision, digest, *, load=False, run=local_docker, capacity=disk_plan):
    receipt = directory / PROOF
    require_private(receipt)
    proof, _ = read_proof(receipt, revision, expected_sha=digest)
    archive = directory / proof["archive"]
    require_private(archive)
    image_id = proof["image_id"]
    tag = f"hyperliquid-bot:paper-{revision}"

    def docker(*args):
        return run(["docker", *args], check=True, capture_output=True, text=True, timeout=30).stdout.strip()

    docker_root = Path(docker("info", "--format", "{{.DockerRootDir}}"))
    if not docker_root.is_absolute():
        raise ValueError("no trusted local Docker root path")
    existing = docker("image", "ls", "--quiet", "--no-trunc", "--filter", f"reference={tag}")
    out = {"revision": revision, "target_tag": tag, "image_id": image_id,
           "already_prepared": bool(existing), "archive_verified": False, "loaded": False,
           "activated": False}
    with archive.open("rb") as source:
        binding = check_archive(source, proof)
        if existing and existing not in binding["aliases"]:
            raise ValueError("immutable paper revision tag already refers to a different image")
        out["archive_verified"] = True
        space = out["space"] = capacity(docker_root, Path("/var/lib/containerd"), ACTIVE, proof)
        if existing:
            if not inspect_bound(existing,proof,binding,run):
                raise ValueError("prepared Docker image could not be inspected")
        elif load and space["allowed"]:
            run(["docker", "image", "load", "--quiet"], stdin=source, check=True,
                capture_output=True, timeout=900)
            loaded_id = next((bound for alias in binding["aliases"]
                              if (bound:=inspect_bound(alias,proof,binding,run))), None)
            if loaded_id is None:
                raise ValueError("neither attested Docker identity could be inspected")
            docker("image", "tag", loaded_id, tag)
            out["runtime_image_id"] = loaded_id
            out["loaded"] = True
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    offhost, intake = sub.add_parser("verify-offhost"), sub.add_parser("prepare")
    for command in (offhost, intake):
        command.add_argument("revision")
        command.add_argument("--directory", type=Path, required=True)
    intake.add_argument("--proof-sha256", required=True)
    intake.add_argument("--load", action="store_true", help="Load and tag only; does not start or stop any service")
    args = parser.parse_args()
    if not REVISION.fullmatch(args.revision):
        parser.error("expected an exact 40-character Git revision")
    try:
        if args.action == "verify-offhost":
            result = verify_offhost(args.directory, args.revision)
        else:
            if not SHA256.fullmatch(args.proof_sha256):
                raise ValueError("provide the receipt digest independently verified off-host")
            import fcntl

            directory = server_paths(args.directory)
            with (open("/run/lock/hyperliquid-paper-image-intake.lock", "a") if args.load else nullcontext()) as lock:
                if lock is not None:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = prepare(directory, args.revision, args.proof_sha256, load=args.load)
    except (ValueError, OSError, TypeError, KeyError, tarfile.TarError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"Paper image intake refused: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.action == "prepare" and not result["already_prepared"] and not result["space"]["allowed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
