import os

import numpy as np
import pytest

import dynome as dn

PDB = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tests", "data", "2EQQ.pdb")
CHROME_ARGS = ["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               "--ignore-gpu-blocklist"]


@pytest.fixture(scope="session")
def ens():
    return dn.load(PDB)


@pytest.fixture(scope="session")
def small_molecule():
    rng = np.random.default_rng(0)
    base = np.array([[-0.05, 0.14, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.2, -0.14, 0.0]])
    top = dn.Topology(["C1", "C2", "C3", "C4"], ["C"] * 4, [0] * 4, ["LIG"], [1], [0])
    return dn.Ensemble(base + rng.normal(0, 0.01, (6, 4, 3)), top)


@pytest.fixture(scope="session")
def browser():
    """The installed Chrome, driven headlessly. Tests that need it are skipped without it."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="chrome", args=CHROME_ARGS)
        except Exception as exc:                                    # no Chrome on this machine
            pytest.skip(f"no browser available: {exc}")
        yield b
        b.close()


@pytest.fixture
def open_page(browser, tmp_path):
    pages = []

    def opener(view, fragment="", offline=True):
        path = view.save(tmp_path / f"view{len(pages)}.html")
        context = browser.new_context(viewport={"width": 820, "height": 860}, offline=offline)
        page = context.new_page()
        page.problems = []
        page.on("pageerror", lambda e: page.problems.append(str(e)))
        page.on("console", lambda m: page.problems.append(m.text) if m.type == "error" else None)
        page.on("requestfailed", lambda r: page.problems.append("request " + r.url))
        page.goto("file://" + str(path) + fragment)
        page.wait_for_selector("body[data-ready=true]", timeout=30000)
        page.wait_for_timeout(400)
        pages.append(context)
        return page
    yield opener
    for context in pages:
        context.close()
