"""Regenerate README screenshots from the Streamlit UI running on the bundled sample data.

Requires (not a project dependency):  pip install playwright   and Google Chrome installed.
Usage:
  rm -f /tmp/shots4.db
  DEMO_MODE=true DATABASE_URL=sqlite:////tmp/shots4.db \
      streamlit run src/support_agent/ui/app.py --server.port 8599 &
  python scripts/capture_screenshots.py
"""

from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)

# Screenshots should show the product, not the offline-mode plumbing: hide the mode banner.
CLEAN_JS = r"""
function clean() {
  document.querySelectorAll('[data-testid=stAlert]').forEach((e) => {
    if (/demo mode|no api key/i.test(e.textContent)) e.style.display = 'none';
  });
}
new MutationObserver(clean).observe(document, {childList: true, subtree: true});
"""


def say(page, text: str, wait_for: str) -> None:
    box = page.get_by_placeholder("Message support")
    box.fill(text)
    box.press("Enter")
    page.get_by_text(wait_for).first.wait_for(timeout=30000)
    # let Streamlit finish its rerun (the "Stop" button / spinner disappears)
    page.locator('[data-testid="stStatusWidget"]').wait_for(state="detached", timeout=30000)
    page.get_by_placeholder("Message support").wait_for()
    page.wait_for_timeout(1200)


def fresh(page) -> None:
    page.get_by_role("button", name="➕ New conversation").click()
    page.wait_for_timeout(1500)
    page.get_by_placeholder("Message support").wait_for()


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1280, "height": 1000}, device_scale_factor=2)
    page.add_init_script(CLEAN_JS)
    page.goto("http://localhost:8599")
    page.get_by_text("Customer Support AI Agent").first.wait_for()
    page.wait_for_timeout(1200)
    page.screenshot(path=OUT / "01-home.png")

    say(page, "Where is my order?", "UPS")
    page.get_by_text("Tools used (2)").first.click()
    page.wait_for_timeout(500)
    page.screenshot(path=OUT / "02-order-status.png", full_page=True)

    fresh(page)
    say(page, "How long does standard shipping take?", "3 to 5 business days")
    page.screenshot(path=OUT / "03-knowledge-base.png", full_page=True)

    fresh(page)
    say(page, "I'd like a refund for my headphones please", "pending approval")
    page.screenshot(path=OUT / "04-refund-request.png", full_page=True)

    fresh(page)
    say(page, "I want to speak to a manager, this is unacceptable", "connecting you")
    page.screenshot(path=OUT / "05-escalation.png", full_page=True)

    page.get_by_role("tab", name="🧑‍💼 Agent console").click()
    page.get_by_role("button", name="✅ Approve").wait_for(timeout=30000)
    page.wait_for_timeout(600)
    page.screenshot(path=OUT / "06-agent-console.png", full_page=True)

    page.get_by_role("tab", name="📊 Monitoring").click()
    page.get_by_text("Conversations handled").wait_for(timeout=30000)
    page.wait_for_timeout(1500)
    page.screenshot(path=OUT / "07-monitoring.png", full_page=True)
    browser.close()
