"""N5 G640: the reply-repeat rule (carthage::text::RepeatTail, native/textstream.h, via build/test_reply_repeat, host
only). The rule: the text ends with at least K whole consecutive copies of its last p bytes, for some p in 1..P, and
the copies cover at least C bytes. Checked against a brute-force reference written here, and on replies shaped like
the recorded ones (research/n5/results/n37/g640_t0/README.md). CPU only."""
import subprocess
from pathlib import Path
from typing import Tuple

import pytest

BIN = Path(__file__).resolve().parents[1] / "build" / "test_reply_repeat"
pytestmark = pytest.mark.skipif(not BIN.exists(), reason="needs build/test_reply_repeat")
K, C, P = 4, 256, 2048


def reference(s: bytes, k: int, c: int, p_max: int) -> int:
    """The count of bytes at which the rule first holds (-1 never), by comparing whole blocks at every prefix."""
    for n in range(1, len(s) + 1):
        for p in range(1, min(p_max, n) + 1):
            m = 1
            while (m + 1) * p <= n and s[n - (m + 1) * p:n - m * p] == s[n - p:n]:
                m += 1
            if m >= k and m * p >= c:
                return n
    return -1


def fire(text: bytes, k: int = K, c: int = C, p: int = P) -> Tuple[int, int, int]:
    out = subprocess.run([str(BIN), str(k), str(c), str(p)], input=text, capture_output=True, check=True).stdout
    at, period, copies = map(int, out.split())
    return at, period, copies


@pytest.mark.parametrize("k,c,p", [(2, 2, 3), (3, 3, 2), (3, 6, 7), (4, 4, 1), (4, 8, 4), (2, 9, 14)])
def test_every_short_string_fires_where_the_reference_does(k, c, p):
    out = subprocess.run([str(BIN), str(k), str(c), str(p), "all", "13"], capture_output=True, check=True).stdout
    rows = [ln.split() for ln in out.decode().splitlines()]
    assert len(rows) == 2 ** 14 - 2
    bad = [(s, int(at)) for s, at in rows if int(at) != reference(s.encode(), k, c, p)]
    assert not bad, bad[:5]


BLOCK = b"".join(b"    raise ValueError('line %03d of the block')\n" % i for i in range(30))  # 1,320 bytes, like weekdays
HEAD = b"<tool_call>\n<function=Bash>\n<parameter=command>\npython3 -c \""


def test_a_block_repeated_to_the_cap_fires_at_its_fourth_copy():
    at, period, copies = fire(HEAD + BLOCK * 9)
    assert (at, period, copies) == (len(HEAD) + 4 * len(BLOCK), len(BLOCK), 4)


def test_the_copies_are_of_the_last_bytes_so_a_head_that_ends_like_the_block_fires_earlier():
    # the head's last byte equals the block's last one: the text ends with four copies of a rotation one byte sooner
    at, period, copies = fire(HEAD + b"\n" + BLOCK * 9)
    assert (at, period, copies) == (len(HEAD) + 4 * len(BLOCK), len(BLOCK), 4)


def test_a_call_written_two_or_three_times_does_not_fire():
    assert fire(HEAD + BLOCK * 2)[0] == -1 and fire((HEAD + BLOCK) * 3)[0] == -1


def test_a_run_of_one_byte_fires_at_c_bytes_and_a_short_run_does_not():
    assert fire(b"text {" + b"{" * 17 + b" more")[0] == -1  # 18 in a row: the longest harmless run recorded
    assert fire(b"ab" + b"{" * 255)[0] == -1
    assert fire(b"ab" + b"{" * 300) == (2 + 256, 1, 256)


def test_the_bytes_bound_is_exact_on_a_block_with_no_smaller_period():
    block = bytes(range(64))  # 4 x 64 = 256
    assert fire(block * 4)[0] == 256 and fire(block * 4, c=257)[0] == -1
    assert fire((block * 4)[:-1])[0] == -1


def test_the_period_bound_is_exact():
    block = bytes(range(200)) + bytes(range(100))  # 300 bytes, no smaller period
    assert fire(block * 5, p=300)[0] == 4 * 300 and fire(block * 5, p=299)[0] == -1


def test_a_block_that_changes_by_one_byte_each_time_does_not_fire():
    text = b"".join(BLOCK[:600] + b"%04d" % i + BLOCK[600:] for i in range(8))
    assert fire(text)[0] == -1


def test_multibyte_text_is_counted_in_bytes():
    block = "é→日本".encode() * 8  # 88 bytes
    at, period, _ = fire(b"x" + block * 4, c=4 * len(block))
    assert at == 1 + 4 * len(block) and period <= len(block)
