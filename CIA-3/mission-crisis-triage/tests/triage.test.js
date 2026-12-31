import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { gunzipSync } from 'node:zlib';
import { cleanText, createModel } from '../demo/triage.js';

const read = (path) => readFileSync(new URL(path, import.meta.url));
const json = (path) => JSON.parse(read(path));
const { buffer, byteOffset, byteLength } = gunzipSync(read('../demo/model/trees.bin.gz'));
const model = createModel(json('../demo/model/model.json'), buffer.slice(byteOffset, byteOffset + byteLength));
const report = json('../demo/model/report.json');
const top = (p) => p.indexOf(Math.max(...p));

test('gives the same chances as Python on every test message, and the published results', () => {
  const confusion = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const rows = json('expected.json');
  let worst = 0;
  for (const [message, genre, answer, ...expected] of rows) {
    const chances = model.predict(message, genre);
    expected.forEach((p, i) => (worst = Math.max(worst, Math.abs(p - chances[i]))));
    confusion[answer][top(chances)]++;
  }
  assert.equal(rows.length, report.test_messages);
  assert.ok(worst < 0.0001, `largest difference: ${worst}`);
  assert.deepEqual(confusion, report.confusion);
});

test('cleans text like train.py', () => {
  assert.equal(cleanText('  HELP!! 3 people at https://a.b/c, near www.x.y  '), 'help people at near');
  assert.equal(cleanText('12345 !!!'), '');
});

test('copes with empty, non-English and very long text', () => {
  for (const message of ['', '   ', '!!!', 'मदद चाहिए', '🌊🌊', 'water '.repeat(5000)]) {
    const chances = model.predict(message);
    assert.ok(Math.abs(chances.reduce((a, b) => a + b) - 1) < 1e-9, message.slice(0, 10));
  }
});

test('explains a prediction with words from the message', () => {
  const words = model.explain('Earthquake! We need medical help and water', 'direct', 0);
  assert.equal(words[0].word, 'earthquake');
  assert.ok(words[0].change > 0);
  assert.ok(words.every(({ word }) => 'earthquake we need medical help and water'.includes(word)));
});

test('the examples on the page still do what their notes say', () => {
  const source = String(read('../demo/page.js'));
  const examples = [...source.matchAll(/\['(.+?)', '(\w+)', 'Should be (\w+)(?:, but it says (\w+))?'\]/g)];
  assert.equal(examples.length, 5);
  for (const [, message, genre, should, says] of examples) {
    assert.equal(model.classes[top(model.predict(message, genre))].toLowerCase(), says ?? should, message);
  }
});
