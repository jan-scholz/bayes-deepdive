"""Tests for compute.html: every Python snippet on the page must run and print what it claims.

Snippets live in <script type="text/x-python"> blocks. Lines of the form

    print(EXPR)  # {{key}} {{key2}}        exact value, checked tightly
    print(EXPR)  # ≈ {{key}}               Monte Carlo value, checked loosely

are rewritten to capture EXPR, which is then compared with an independent SciPy reference.
A second test renders the page in headless Chrome and checks that the values the JavaScript
writes into those comments match what the rendered code prints.
"""

import contextlib
import html
import io
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

PAGE = Path(__file__).resolve().parents[1] / "compute.html"
CASES = [(1.2, 1.0), (0.0, 1.0), (-3.5, 0.4), (2.0, 2.5), (4.75, 0.2)]  # (y, sigma); mu is 0 as on the page
MU = 0.0


def reference(y, mu, sigma):
    z = (y - mu) / sigma
    lo80, hi80 = norm.ppf([0.1, 0.9], mu, sigma)
    lo95, hi95 = norm.ppf([0.025, 0.975], mu, sigma)

    def iscore(lo, hi, a):
        return (hi - lo) + 2 / a * max(0, lo - y) + 2 / a * max(0, y - hi)

    return {
        "z": z, "abs_err": abs(y - mu), "sq_err": (y - mu) ** 2,
        "pdf": norm.pdf(y, mu, sigma), "log_score": -norm.logpdf(y, mu, sigma),
        "ds": z**2 + 2 * np.log(sigma), "pit": norm.cdf(z),
        "lo80": lo80, "hi80": hi80, "lo95": lo95, "hi95": hi95,
        "in80": bool(lo80 <= y <= hi80), "in95": bool(lo95 <= y <= hi95),
        "is80": iscore(lo80, hi80, 0.2), "is95": iscore(lo95, hi95, 0.05),
        "crps": sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)),
    }


# ---------------------------------------------------------------- snippet extraction
class _Snippets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.found, self._cur, self._section = [], None, "top"

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "h2" and "id" in a:
            self._section = a["id"]
        if tag == "script" and a.get("type") == "text/x-python":
            self._cur = {"id": f"{self._section}-{a.get('data-lib')}", "slow": "data-slow" in a, "code": ""}

    def handle_data(self, data):
        if self._cur is not None:
            self._cur["code"] += data

    def handle_endtag(self, tag):
        if tag == "script" and self._cur is not None:
            self._cur["code"] = self._cur["code"].strip("\n").rstrip()
            self.found.append(self._cur)
            self._cur = None


def snippets():
    p = _Snippets()
    p.feed(PAGE.read_text())
    return p.found


SNIPPETS = snippets()
PRINT_SRC = re.compile(r"^(\s*)print\((.*)\)\s*#\s*(≈\s*)?((?:\{\{\w+\}\}\s*)+)$")


def run_capturing(code, pattern, parse_expected):
    """Rewrite matching print lines to capture their argument, exec, return [(expr, actual, expected, approx)]."""
    lines, checks = [], []
    for line in code.splitlines():
        m = pattern.match(line)
        if m:
            indent, expr, approx, tail = m.groups()
            checks.append((expr, parse_expected(tail), bool(approx)))
            line = f"{indent}__out__.append(({expr}))"
        lines.append(line)
    ns = {"__out__": []}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile("\n".join(lines), "<snippet>", "exec"), ns)
    assert len(ns["__out__"]) == len(checks), "a checked print line did not run"
    return [(e, a, x, ap) for (e, x, ap), a in zip(checks, ns["__out__"])]


def as_tuple(v, n):
    return tuple(v) if n > 1 else (v,)


# ---------------------------------------------------------------- test 1: source snippets vs SciPy
PARAMS = [pytest.param(s, y, sigma, id=f"{s['id']}-y{y}-s{sigma}")
          for s in SNIPPETS for y, sigma in (CASES[:1] if s["slow"] else CASES)]


@pytest.mark.parametrize("snippet,y,sigma", PARAMS)
def test_snippet_prints_reference_values(snippet, y, sigma):
    code = snippet["code"]
    for k, v in {"y": y, "mu": MU, "sigma": sigma}.items():
        code = code.replace("{{" + k + "}}", repr(float(v)))
    ref = reference(y, MU, sigma)
    results = run_capturing(code, PRINT_SRC, lambda tail: re.findall(r"\{\{(\w+)\}\}", tail))
    if not snippet["slow"]:
        assert results, "snippet has no checked print lines"
    # PyMC's own Normal logp/logcdf agree with SciPy to ~1e-8, not to the last bit
    rel = 1e-7 if snippet["id"].endswith("-pymc") else 1e-9
    # The draws snippets claim ≈ closed form only away from the far tails, where parameter
    # uncertainty dominates the mixture (the page says so)
    tail = abs(ref["z"]) > 3
    for expr, actual, keys, approx in results:
        for key, got in zip(keys, as_tuple(actual, len(keys))):
            want = ref[key]
            if isinstance(want, bool):
                assert bool(got) is want, f"{expr} -> {key}"
            elif approx:
                if tail:
                    continue
                assert got == pytest.approx(want, rel=0.05, abs=0.03), f"{expr} -> {key}"
            else:
                assert got == pytest.approx(want, rel=rel, abs=1e-12), f"{expr} -> {key}"


# ---------------------------------------------------------------- test 2: rendered page in Chrome
CHROME = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                           shutil.which("google-chrome"), shutil.which("chromium")) if c and Path(c).exists()), None)
VALUE = r"(?:-?\d+\.\d+|True|False|-?inf)"
PRINT_DOM = re.compile(rf"^(\s*)print\((.*)\)\s*#\s*(≈\s*)?((?:{VALUE}\s*)+)$")


class _RenderedCode(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks, self._depth = [], 0

    def handle_starttag(self, tag, attrs):
        if tag == "pre" and "hl" in (dict(attrs).get("class") or ""):
            self._depth = 1
            self.blocks.append("")
        elif self._depth and tag == "pre":
            self._depth += 1

    def handle_endtag(self, tag):
        if self._depth and tag == "pre":
            self._depth -= 1

    def handle_data(self, data):
        if self._depth:
            self.blocks[-1] += data


@pytest.mark.skipif(CHROME is None, reason="Chrome not installed")
@pytest.mark.parametrize("y,sigma", [(1.2, 1.0), (-3.5, 0.4), (4.75, 0.2)])
def test_rendered_comments_match_code_output(y, sigma):
    dom = subprocess.run([CHROME, "--headless", "--disable-gpu", "--dump-dom", f"{PAGE.as_uri()}?y={y}&sigma={sigma}"],
                         capture_output=True, text=True, timeout=90, check=True).stdout
    p = _RenderedCode()
    p.feed(dom)
    blocks = [html.unescape(b) for b in p.blocks]
    assert len(blocks) == len(SNIPPETS)
    exact_lines = 0
    for code in blocks:
        assert f"y, mu, sigma = {y}, 0.0, {sigma}" in code
        if "pm.sample(" in code:
            continue
        for expr, actual, shown, approx in run_capturing(code, PRINT_DOM, lambda tail: tail.split()):
            if approx:
                continue
            exact_lines += 1
            for tok, got in zip(shown, as_tuple(actual, len(shown))):
                if tok in ("True", "False"):
                    assert bool(got) is (tok == "True"), f"{expr}: page shows {tok}"
                else:
                    assert float(got) == pytest.approx(float(tok), abs=5.1e-5), f"{expr}: page shows {tok}, code gives {got}"
    assert exact_lines >= 20
