from app.bugs import BUGS
from app.workspace import BUG_ID_RE


def test_ids_valid_and_unique():
    ids = [b["id"] for b in BUGS]
    assert len(ids) == len(set(ids))
    assert all(BUG_ID_RE.match(i) for i in ids)