from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
import shutil

d=np.load('artifacts/results.npz')
with sync_playwright() as pw:
    browser=pw.chromium.launch()
    page=browser.new_page()
    page.on('pageerror',lambda e: print(e))
    page.goto(Path('Galaxy10.html').resolve().as_uri())
    page.wait_for_selector('#scores strong')
    for k in range(10):
        page.locator('#samples button').nth(k).click()
        page.wait_for_function("document.querySelector('#status').textContent!=='Calcul en cours…'")
        p=page.eval_on_selector('#scores','e=>JSON.parse(e.dataset.values)')
        ref=d['probs'][np.flatnonzero(d['truth']==k)[0]]
        print(k,np.max(abs(p-ref)))
        np.testing.assert_allclose(p,ref,atol=2e-5)
    page.uncheck('#tta')
    page.wait_for_function("document.querySelector('#status').textContent!=='Calcul en cours…'")
    browser.close()
