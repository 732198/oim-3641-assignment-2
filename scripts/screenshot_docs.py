"""One-off helper (not part of the app): drive the Swagger UI at /docs,
send a real prediction with Try it out, and screenshot the response.
Run: .venv/bin/python scripts/screenshot_docs.py
"""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BODY = {
    "age": 39,
    "workclass": "State-gov",
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

OUT = Path(__file__).parent.parent / "images" / "fastapi_docs.png"

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path="/home/hatch/workspace/.chrome-tmp/chrome-linux64/chrome",
        args=["--no-sandbox", "--disable-dev-shm-usage"],
    )
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.goto("http://127.0.0.1:8000/docs")
    page.wait_for_selector("text=Adult Income Prediction API")
    # Open the POST /predict block and try it out.
    page.click("#operations-default-predict_predict_post >> text=POST")
    page.click(".try-out__btn")
    page.wait_for_selector("textarea")
    page.fill("textarea", json.dumps(BODY, indent=2))
    page.click(".execute-wrapper .btn.execute")
    page.wait_for_selector(".responses-table", timeout=15000)
    page.wait_for_timeout(1000)
    # Check the response shown on the page.
    resp_text = page.inner_text(".responses-table")
    print("Response table on page:", resp_text[:300].replace("\n", " | "))
    assert "200" in resp_text and "<=50K" in resp_text, "unexpected docs response"
    page.locator(".live-responses-table").scroll_into_view_if_needed()
    page.wait_for_timeout(500)
    page.screenshot(path=str(OUT), full_page=False)
    print("Saved", OUT)
    browser.close()
