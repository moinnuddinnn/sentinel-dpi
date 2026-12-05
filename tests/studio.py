"""Browser smoke test. Run with Playwright and Chromium installed. Starts a disposable federation."""

import os, signal, subprocess, sys, tempfile, time
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


def exercise(state):
    passwords = dict(
        line.split("=", 1) for line in (state / "local.env").read_text().splitlines()
    )
    with sync_playwright() as pw:
        opts = {"headless": True}
        if os.getenv("CHROMIUM"):
            opts["executable_path"] = os.environ["CHROMIUM"]
        browser = pw.chromium.launch(**opts)

        def desk(role, mobile=False):
            context = browser.new_context(
                viewport={"width": 390 if mobile else 1200, "height": 850}
            )
            p = context.new_page()
            p.goto("http://127.0.0.1:8080")
            p.get_by_role("combobox", name="Workspace", exact=True).select_option(role)
            p.get_by_label("Workspace password").fill(
                passwords[role.upper() + "_PASSWORD"]
            )
            p.get_by_role("button", name="Sign in").click()
            expect(p.get_by_role("button", name="Sign out")).to_be_visible()
            return p

        op = desk("operator")
        wallet = desk("wallet", True)
        audit = desk("auditor")
        op.get_by_role("button", name="Authorize request").click()
        expect(op.locator("#outcome")).to_contain_text("PERMIT")
        wallet.get_by_role("button", name="Revoke mandate").click()
        expect(wallet.locator("#terms")).to_contain_text("REVOKED")
        op.get_by_role("button", name="Apply payment").click()
        expect(op.locator("#outcome")).to_contain_text("DENY")
        wallet.get_by_role("button", name="Grant new mandate").click()
        expect(wallet.locator("#terms")).to_contain_text("ACTIVE")
        op.get_by_role("combobox", name="Authenticated session").select_option(
            "step-up"
        )
        op.get_by_role("button", name="Authorize request").click()
        expect(op.locator("#outcome")).to_contain_text("REVIEW")
        op.locator("#history button").first.click()
        op.get_by_role("button", name="Recheck with routine session").click()
        expect(op.locator("#outcome")).to_contain_text("PERMIT")
        audit.get_by_role("button", name="Refresh").click()
        for _ in range(24):
            audit.locator("#history button").first.click()
            if audit.get_by_role("button", name="Test a modified copy").count():
                break
            time.sleep(0.25)
        expect(audit.locator("#verdict")).to_contain_text("Verified")
        audit.get_by_role("button", name="Test a modified copy").click()
        expect(audit.locator("#verdict")).to_contain_text("Modified copy rejected")
        assert wallet.evaluate("document.documentElement.scrollWidth <= innerWidth")
        print(
            "PASS desktop operator and auditor, mobile wallet, recheck, browser integrity verification."
        )
        browser.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="sentinel-browser-") as d:
        state = Path(d) / "state"
        log = Path(d) / "run.log"
        python = os.getenv("SENTINEL_PYTHON", sys.executable)
        with log.open("w") as out:
            proc = subprocess.Popen(
                [python, str(ROOT / "scripts/run.py"), "--state", str(state)],
                stdout=out,
                stderr=out,
            )
            try:
                for _ in range(100):
                    if proc.poll() is not None:
                        raise RuntimeError("Federation startup failed")
                    if "Ctrl-C stops" in log.read_text():
                        break
                    time.sleep(0.2)
                exercise(state)
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                proc.wait(timeout=35)
