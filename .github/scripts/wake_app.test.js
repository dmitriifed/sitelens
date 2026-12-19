// Tests wake_app.js against local stand-in pages. The real demo is never contacted.
// Run:  node --test .github/scripts/wake_app.test.js   (needs playwright + chromium)
const test = require('node:test');
const assert = require('node:assert');
const http = require('node:http');
const { chromium } = require('playwright');
const { wake } = require('./wake_app.js');

// Each page draws its content with a delay, as the real one does.
const button = (onclick) => `setTimeout(() => {
  document.body.innerHTML = '<button>Yes, get this app back up!</button>';
  document.querySelector('button').onclick = () => { fetch('/clicked'); ${onclick} };
}, 500);`;
const app = `document.body.innerHTML = '<iframe srcdoc="<div data-testid=stApp>app</div>"></iframe>';`;
const PAGES = {
  asleep: button(`document.body.innerHTML = 'starting'; setTimeout(() => { ${app} }, 500);`),
  awake: `setTimeout(() => { ${app} }, 500);`,
  stuck: button(''),
  blank: '',
};

async function run(name) {
  let clicks = 0;
  const server = http.createServer((req, res) => {
    if (req.url === '/clicked') clicks += 1;
    res.setHeader('Content-Type', 'text/html');
    res.end(`<body></body><script>${PAGES[name]}</script>`);
  });
  await new Promise((done) => server.listen(0, '127.0.0.1', done));
  const browser = await chromium.launch();
  try {
    const url = `http://127.0.0.1:${server.address().port}/`;
    const ok = await wake(await browser.newPage(), url, { timeoutMs: 4000, pollMs: 100, holdMs: 200 });
    return { ok, clicks };
  } finally {
    await browser.close();
    server.close();
  }
}

test('asleep: waits for the late button, clicks once, sees the app', async () => {
  assert.deepStrictEqual(await run('asleep'), { ok: true, clicks: 1 });
});
test('awake: succeeds without a click', async () => {
  assert.deepStrictEqual(await run('awake'), { ok: true, clicks: 0 });
});
test('sleep screen still up after the click: fails', async () => {
  assert.deepStrictEqual(await run('stuck'), { ok: false, clicks: 1 });
});
test('nothing ever renders: fails', async () => {
  assert.deepStrictEqual(await run('blank'), { ok: false, clicks: 0 });
});
