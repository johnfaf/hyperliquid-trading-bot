from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from scripts import intake_paper_image as intake

REV = "a" * 40


def package(directory, *, tags=None, restore=True):
    config = b'{"os":"linux","architecture":"amd64"}'
    key = sha256(config).hexdigest()
    archive = directory / f"paper-image-{REV}.tar.gz"
    config_path = f"blobs/sha256/{key}"
    with tarfile.open(archive, "w:gz") as tar:
        entries = {
            "manifest.json": json.dumps([{"Config": config_path, "RepoTags": tags, "Layers": []}]).encode(),
            config_path: config,
        }
        for name, body in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(body)
            tar.addfile(member, BytesIO(body))
    proof = {
        "version": 1, "evidence_class": intake.SYNTHETIC, "source_revision": REV,
        "image_id": f"sha256:{key}", "image_bytes": 1000, "verified_ledgers": sorted(intake.REQUIRED),
        "actual_trading_data_used": False, "live_approved": False,
        "archive": archive.name, "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
        "restored_dashboard": {"passed": restore, "revision": REV, "image_id": f"sha256:{key}", "worker_started": False,
                               "broker_connectivity_tested": False, "live_approved": False},
    }
    receipt = json.dumps(proof).encode()
    (directory / intake.PROOF).write_bytes(receipt)
    return proof, sha256(receipt).hexdigest()


def test_verify_binds_both_artifacts_to_exact_ci_source(tmp_path):
    proof, digest = package(tmp_path)
    seen = []

    result = intake.verify_offhost(tmp_path, REV, run=lambda args, **_: seen.append(args))
    assert result["proof_sha256"] == digest
    assert result["archive_sha256"] == proof["archive_sha256"]
    assert [Path(cmd[3]).name for cmd in seen] == [intake.PROOF, proof["archive"]]
    for args in seen:
        assert args[args.index("--signer-workflow")+1] == intake.WORKFLOW
        assert args[args.index("--source-ref")+1] == "refs/heads/main"
        assert args[args.index("--source-digest")+1] == REV


def test_refuse_archive_tags_and_changed_proof_or_archive(tmp_path):
    proof, _ = package(tmp_path, tags=["hyperliquid-bot:vps"])
    with (tmp_path / proof["archive"]).open("rb") as archive:
        with pytest.raises(ValueError, match="untagged"):
            intake.check_archive(archive, proof)
    with pytest.raises(ValueError, match="pinned SHA-256"):
        intake.read_proof(tmp_path / intake.PROOF, REV, expected_sha="f"*64)
    proof, _ = package(tmp_path)
    archive = tmp_path / proof["archive"]
    raw = archive.read_bytes()
    archive.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with archive.open("rb") as source:
        with pytest.raises(ValueError, match="differs"):
            intake.check_archive(source, proof)
    package(tmp_path, restore=False)
    with pytest.raises(ValueError, match="not a complete synthetic restore"):
        intake.read_proof(tmp_path / intake.PROOF, REV)


def test_capacity_reserves_containerd_and_active_book_separately(tmp_path):
    got = {"docker": 8*intake.GIB, "containerd": 5*intake.GIB, "active": 2*intake.GIB}

    def plan():
        return intake.disk_plan(tmp_path/"docker", tmp_path, tmp_path/"active",
                                {"archive_bytes": intake.GIB, "image_bytes": 2*intake.GIB},
                                usage=lambda path: SimpleNamespace(free=got.get(path.name, got["containerd"])))

    assert plan()["required_bytes"]["containerd"] == 8*intake.GIB + intake.IMPORT_MARGIN
    assert not plan()["allowed"]
    got.update(docker=9*intake.GIB, containerd=9*intake.GIB, active=intake.GIB)
    assert not plan()["allowed"]


@pytest.mark.parametrize("load,room,expected", [(False, True, False), (True, False, False), (True, True, True)])
def test_candidate_load_cannot_activate_or_change_running_tag(tmp_path, monkeypatch, load, room, expected):
    proof, digest = package(tmp_path)
    monkeypatch.setattr(intake, "require_private", lambda *a, **kw: None)
    actions = []

    def docker(args, **kwargs):
        command = args[1:]
        actions.append(command)
        if command[0] == "info":
            return SimpleNamespace(stdout=str(tmp_path))
        if command[:2] == ["image", "ls"]:
            return SimpleNamespace(stdout="")
        if command[:2] == ["image", "load"]:
            assert kwargs["stdin"].read(2) == b"\x1f\x8b"
            return SimpleNamespace(stdout="")
        if command[:2] == ["image", "inspect"]:
            return SimpleNamespace(stdout=json.dumps([{
                "Id": proof["image_id"], "Os": "linux", "Architecture": "amd64", "Size": proof["image_bytes"],
                "Config": {"User": "bot", "Labels": {"org.opencontainers.image.revision": REV}},
            }]))
        assert command == ["image", "tag", proof["image_id"], f"hyperliquid-bot:paper-{REV}"]
        return SimpleNamespace(stdout="")

    result = intake.prepare(tmp_path, REV, digest, load=load, run=docker, capacity=lambda *_: {"allowed": room})
    assert result["loaded"] is expected
    assert result["archive_verified"] and not result["activated"]
    assert all(a[0] == "info" or a[0] == "image" for a in actions)
    if not expected:
        assert len(actions) == 2


def test_existing_revision_tag_cannot_be_overwritten(tmp_path, monkeypatch):
    _, digest = package(tmp_path)
    monkeypatch.setattr(intake, "require_private", lambda *a, **kw: None)

    def docker(args, **_):
        if args[1] == "info":
            return SimpleNamespace(stdout=str(tmp_path))
        assert args[1:3] == ["image", "ls"]
        return SimpleNamespace(stdout="sha256:"+"b"*64)

    with pytest.raises(ValueError, match="already refers"):
        intake.prepare(tmp_path, REV, digest, load=True, run=docker)


def test_oci_alias_is_bound_to_config_layers_and_exact_descriptor(tmp_path):
    legacy, _ = package(tmp_path)
    path = tmp_path/legacy["archive"]
    with tarfile.open(path,"r:gz") as tar:
        entries = {member.name:tar.extractfile(member).read() for member in tar}
    descriptor = json.dumps({"config":{"digest":legacy["image_id"]},"layers":[]}).encode()
    manifest = sha256(descriptor).hexdigest()
    entries["blobs/sha256/"+manifest]=descriptor
    entries["index.json"]=json.dumps({"manifests":[{"digest":"sha256:"+manifest,"size":len(descriptor),
                                                    "mediaType":intake.OCI_MANIFEST}]}).encode()
    with tarfile.open(path,"w:gz") as tar:
        for name,body in entries.items():
            entry=tarfile.TarInfo(name)
            entry.size=len(body)
            tar.addfile(entry,BytesIO(body))
    proof={**legacy,"archive_bytes":path.stat().st_size,"archive_sha256":sha256(path.read_bytes()).hexdigest()}
    with path.open("rb") as source:
        bound=intake.check_archive(source,proof)
    assert bound["aliases"]==[legacy["image_id"],"sha256:"+manifest]
    descriptor_id="sha256:"+manifest
    data={"Id":descriptor_id,"Descriptor":{"digest":descriptor_id},"Os":"linux","Architecture":"amd64",
          "Size":2*proof["image_bytes"],"Config":{"User":"bot","Labels":{"org.opencontainers.image.revision":REV}}}
    assert intake.inspect_bound(descriptor_id,proof,bound,
                                lambda *a,**kw:SimpleNamespace(stdout=json.dumps([data])))==descriptor_id
    data["Descriptor"]["digest"]=legacy["image_id"]
    with pytest.raises(ValueError,match="attested"):
        intake.inspect_bound(descriptor_id,proof,bound,lambda *a,**kw:SimpleNamespace(stdout=json.dumps([data])))
