// Load the demo in a real browser and wake it if it is asleep.
// Exit code 0: the app itself rendered. Exit code 1: it did not.
//
// The page is blank at first: the sleep screen and the app are both drawn by
// JavaScript some seconds after the load event. So the script polls until it
// sees one of the two, and never reads "no button yet" as "awake".

const WAKE_BUTTON = /get this app back up/i;       // on the sleep screen
const APP_ROOT = '[data-testid="stApp"]';          // root element of a running Streamlit app

// 'asleep', 'awake', or 'loading' when neither has rendered yet.
// On Community Cloud the app sits in an iframe, so every frame is checked.
async function readState(page) {
  let state = 'loading';
  for (const frame of page.frames()) {
    try {
      if (await frame.getByRole('button', { name: WAKE_BUTTON }).count()) return 'asleep';
      if (await frame.locator(APP_ROOT).count()) state = 'awake';
    } catch (e) {
      // The frame was replaced while it was being read. The next poll sees the new one.
    }
  }
  return state;
}

async function wake(page, url, { timeoutMs = 300000, pollMs = 2000, reclickMs = 60000, holdMs = 20000 } = {}) {
  const start = Date.now();
  const log = (msg) => console.log(`${((Date.now() - start) / 1000).toFixed(1)}s  ${msg}`);
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: Math.min(120000, timeoutMs) });
  } catch (e) {
    log(`page load slow or failed, still polling: ${e.message}`);
  }

  let last = null;
  let clickedAt = -Infinity;
  while (Date.now() - start < timeoutMs) {
    const state = await readState(page);
    if (state !== last) log(state);
    last = state;
    if (state === 'awake') {
      await page.waitForTimeout(holdMs);           // stay long enough to count as a visit
      last = await readState(page);
      log(`after the hold: ${last}`);
      if (last === 'awake') return true;
    } else if (state === 'asleep' && Date.now() - clickedAt > reclickMs) {
      log('clicking the wake button');
      clickedAt = Date.now();
      await page.getByRole('button', { name: WAKE_BUTTON }).first().click({ timeout: 10000 })
        .catch((e) => log(`click failed: ${e.message}`));
    }
    await page.waitForTimeout(pollMs);
  }
  log(`gave up, last state: ${last}`);
  return false;
}

module.exports = { wake };

if (require.main === module) {
  const { chromium } = require('playwright');
  (async () => {
    const browser = await chromium.launch();
    const ok = await wake(await browser.newPage(), 'https://sitelens.streamlit.app/');
    await browser.close();
    process.exit(ok ? 0 : 1);
  })().catch((e) => { console.error(e); process.exit(1); });
}
