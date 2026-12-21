#!/usr/bin/env -S node --expose-internals
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const path = new URL('../../crates/integrations/computer-repl/src/cua_driver.mjs', import.meta.url);
const provider = readFileSync(path, 'utf8').replace('__CATALOG__', '[]').split('let queue = Promise.resolve();')[0];
const source = provider + 'export { BrowserTab, NativeApp, driver, handle, runCell };';
const { BrowserTab, NativeApp, driver, handle, runCell } = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
const data = 'iVBORw0KGgoAAAANSUhEUgAAB4AAAAQ4';
const native = [];
const events = [];
driver.supports = async () => false;
driver.call = async (name, args) => {
  if (name === 'get_window_state') return { content: [{ type: 'image', data }] };
  native.push(args);
};
globalThis.app = new NativeApp({ pid: 1 }, { window_id: 2 });
globalThis.tab = new BrowserTab({ id: '1' }, 3);
tab.cdp = async commands => commands.map(([method, params]) => {
  if (method === 'Runtime.evaluate') return { result: { value: [0, 0, 960, 540, 960, 540] } };
  if (method === 'Page.captureScreenshot') return { data };
  events.push(params);
});
const shot = await runCell('await app.getScreenshot(); await tab.getScreenshot()', 5000);
assert.equal(shot.isError, false);
assert.equal(shot.content.length, 2);
const dimensions = { source: [1920, 1080], sent: [1568, 882] };
await handle({ method: 'notifications/imageSizes', params: { images: [dimensions, dimensions] } });
for (const target of [app, tab]) {
  await target.click([1500, 441]);
  await target.scroll([784, 441], 'down', { pixels: 441 });
  await target.drag([392, 441], [784, 441]);
}
const point = ({ x, y }) => [x, y];
assert.deepEqual(point(native[0]), [1837, 540]);
assert.deepEqual([...point(native[1]), native[1].amount], [960, 540, 540]);
const { from_x, from_y, to_x, to_y } = native[2];
assert.deepEqual([from_x, from_y, to_x, to_y], [480, 540, 960, 540]);
assert.deepEqual(point(events[0]), [918, 270]);
const wheel = events.find(event => event.type === 'mouseWheel');
assert.deepEqual([...point(wheel), wheel.deltaY], [480, 270, 270]);
assert.deepEqual(point(events.filter(event => event.type === 'mousePressed').at(-1)), [240, 270]);
assert.deepEqual(point(events.at(-1)), [480, 270]);
await tab.playwright.mouse.click(400, 250);
assert.deepEqual(point(events.at(-1)), [400, 250]);
const hidden = await runCell('await app.getScreenshot({ emit: false }); await tab.getScreenshot()', 5000);
assert.equal(hidden.content.length, 1);
await handle({ method: 'notifications/imageSizes', params: { images: [{ source: [960, 540], sent: [960, 540] }] } });
await app.click([784, 441]);
await tab.click([784, 441]);
assert.deepEqual(point(native.at(-1)), [960, 540]);
assert.deepEqual(point(events.at(-1)), [784, 441]);
