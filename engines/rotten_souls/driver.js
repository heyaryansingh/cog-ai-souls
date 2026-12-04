// One Rotten Souls instance in headless Chromium, driven over stdin/stdout JSON lines.
// in:  {"cmd":"reset"} | {"cmd":"step","a":{"mx":0,"my":1,"run":false,"press":"light"},"n":3} | {"cmd":"quit"}
// out: the game state after the command, one JSON object per line
const { chromium } = require('playwright');
const readline = require('readline');
(async () => {
  const url = process.argv[2] || 'http://localhost:5173/?rl&mudo&baixo';
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--mute-audio'] });
  const pg = await b.newPage({ viewport: { width: 320, height: 180 } });
  pg.on('pageerror', e => process.stderr.write('pageerror ' + e.message + '\n'));
  await pg.goto(url, { timeout: 180000 });
  await pg.waitForFunction(() => window.__rlReady === true, null, { timeout: 240000 });
  process.stdout.write(JSON.stringify({ ready: true }) + '\n');
  const rl = readline.createInterface({ input: process.stdin });
  for await (const line of rl) {
    const m = JSON.parse(line);
    if (m.cmd === 'quit') break;
    const s = m.cmd === 'reset' ? await pg.evaluate(() => window.__rl.reset())
      : await pg.evaluate(([a, n]) => window.__rl.step(a, n, false), [m.a, m.n || 3]);
    process.stdout.write(JSON.stringify(s) + '\n');
  }
  await b.close(); process.exit(0);
})();
