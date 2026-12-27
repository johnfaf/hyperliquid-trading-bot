"""Every guide can be found from docs/README.md, and no link between the guides leads nowhere."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "deploy").rglob("*.md")),
          ROOT / "tradingview" / "README.md"]


def links(page: Path) -> list[str]:
    found = re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8"))
    return [link for link in found if not link.startswith(("https://", "http://", "mailto:", "/"))]


def headings(page: Path) -> set[str]:
    """The names under which GitHub offers the headings of a page as targets of a link."""
    lines = re.findall(r"^#+ (.*)$", page.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"[^\w\- ]", "", line.lower()).strip().replace(" ", "-") for line in lines}


def test_the_index_names_every_guide():
    listed = {link.split("#")[0] for link in links(ROOT / "docs" / "README.md")}
    assert {path.name for path in (ROOT / "docs").iterdir()} - {"README.md"} == listed


def test_no_link_leads_nowhere():
    broken = []
    for page in GUIDES:
        for link in links(page):
            path, _, heading = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            if not target.exists() or (heading and heading not in headings(target)):
                broken.append(f"{page.relative_to(ROOT)}: {link}")
    assert broken == []
