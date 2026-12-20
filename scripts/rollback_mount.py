"""Ask systemd to retry the configured rollback mount after a delayed volume attachment."""
from pathlib import Path
from subprocess import check_output, run
from uuid import UUID

TARGET = Path("/srv/hyperliquid-bot/rollbacks")
REQUIRED = {"nosuid", "nodev", "noexec"}


def check_target(path, expected):
    if path.resolve(strict=True) != path or path.stat().st_uid != 0 or path.stat().st_mode & 0o022:
        raise ValueError("unsafe rollback path")
    if path.is_mount():
        actual, kind, opts = check_output(
            ["findmnt", "-rn", "-M", path, "-o", "UUID,FSTYPE,OPTIONS"], text=True).split()
        if (actual != expected or kind != "ext4"
                or not REQUIRED.union({"rw"}).issubset(opts.split(","))):
            raise ValueError("unexpected volume or mount options")
        return True
    if any(path.iterdir()):
        raise ValueError("refusing to hide rollback data on root")
    return False


def ensure(path):
    source, kind, opts = check_output(
        ["findmnt", "-srn", "-T", path, "-o", "SOURCE,FSTYPE,OPTIONS"], text=True).split()
    expected = str(UUID(source.removeprefix("UUID=")))
    if source != "UUID=" + expected or kind != "ext4" or not REQUIRED.issubset(opts.split(",")):
        raise ValueError("expected a UUID-pinned, restricted ext4 rollback volume")
    if check_target(path, expected):
        return
    block = Path("/dev/disk/by-uuid") / expected
    if not block.is_block_device() or block.resolve() != Path("/dev/disk/by-label/hl-rollbacks").resolve(strict=True):
        raise ValueError("rollback volume not ready")
    unit = check_output(["systemd-escape", "--path", "--suffix=mount", path], text=True).strip()
    run(["systemctl", "start", unit], check=True, timeout=90)
    if not check_target(path, expected):
        raise RuntimeError("rollback mount not visible")


if __name__ == "__main__":
    ensure(TARGET)
