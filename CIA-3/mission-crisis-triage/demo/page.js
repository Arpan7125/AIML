import { loadModel } from './triage.js';

const $ = (id) => document.getElementById(id);
const percent = (share) => `${Math.round(share * 100)}%`;
const element = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

const GOOD = [
  ['Three people are trapped under a collapsed building near the market. We need rescue urgently!', 'direct', 'Should be critical'],
  ['We have had no clean drinking water or food for two days. There are 40 families here.', 'direct', 'Should be high'],
  ['The council will hold a press briefing tomorrow about the new road budget.', 'news', 'Should be low'],
];
const BAD = [
  ['He is bleeding badly and we cannot stop it', 'direct', 'Should be critical, but it says low'],
  ['I read a book about the 1906 earthquake', 'social', 'Should be low, but it says critical'],
];

let model;

function describeWords(words, name) {
  const strong = words.filter(({ change }) => Math.abs(change) >= 0.02).slice(0, 4);
  if (words.length === 0) return 'The model does not know any word in this message, so this is a guess.';
  if (strong.length === 0) return 'No single word decided this. Taking any one out changes little.';
  const list = strong.map(({ word, change }) => `“${word}” ${change > 0 ? 'raised' : 'lowered'} it by ${Math.round(Math.abs(change) * 100)}`);
  return `Words that moved the chance of ${name}, in percentage points: ${list.join(', ')}.`;
}

function show() {
  const message = $('message').value;
  if (!model || !message.trim()) return;
  const chances = model.predict(message, $('genre').value);
  const best = chances.indexOf(Math.max(...chances));
  const name = model.classes[best];

  document.querySelector('.tag').dataset.tone = name;
  $('verdict').textContent = `${name} priority`;
  $('chances').replaceChildren(
    ...chances.map((share, i) => {
      const fill = element('span');
      fill.style.width = percent(share);
      const row = element('li', {}, element('span', { textContent: model.classes[i] }), element('span', { className: 'bar' }, fill), element('span', { className: 'percent', textContent: percent(share) }));
      row.dataset.tone = model.classes[i];
      return row;
    }),
  );
  $('words').textContent = describeWords(model.explain(message, $('genre').value, best), name.toLowerCase());
}

function addExamples(box, examples) {
  for (const [text, genre, note] of examples) {
    const button = element('button', { type: 'button' }, text, element('small', { textContent: note }));
    button.addEventListener('click', () => {
      $('message').value = text;
      $('genre').value = genre;
      show();
      document.querySelector('.tag').scrollIntoView({ block: 'center' });
    });
    box.append(button);
  }
}

function showResults({ test_messages, accuracy, recall, confusion }, classes) {
  $('summary').textContent =
    `On ${test_messages.toLocaleString('en')} messages it had not seen, it was right ${percent(accuracy)} of the time ` +
    `and found ${percent(recall.Critical)} of the critical ones. Each row shows where the messages ended up.`;
  $('results').replaceChildren(
    ...confusion.map((row, i) =>
      element('tr', {}, element('th', { scope: 'row', textContent: classes[i] }),
        ...row.map((count, j) => element('td', { textContent: count.toLocaleString('en'), className: i === j ? 'right' : '' }))),
    ),
  );
}

addExamples($('good'), GOOD);
addExamples($('bad'), BAD);
$('form').addEventListener('submit', (event) => {
  event.preventDefault();
  show();
});

try {
  const base = new URL('model/', import.meta.url);
  const [loaded, report] = await Promise.all([loadModel(base), fetch(new URL('report.json', base)).then((r) => r.json())]);
  model = loaded;
  showResults(report, model.classes);
  $('submit').textContent = 'Check priority';
  $('submit').disabled = false;
  show();
} catch (error) {
  console.error(error);
  $('submit').textContent = 'Not available';
  $('verdict').textContent = 'The model could not be loaded';
  $('words').textContent = 'Check your connection and reload the page.';
}
