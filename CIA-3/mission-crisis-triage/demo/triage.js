// Runs the trained model in the browser. The same steps as train.py, in the
// same order; tests/triage.test.js compares the two on every test message.

/** Lower case, letters only. Must match clean_text() in train.py. */
export function cleanText(text) {
  return text
    .toLowerCase()
    .replace(/http\S+|www\S+/g, ' ')
    .replace(/[^a-z\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function readTrees(buffer, offset, { nodes, starts }) {
  const at = (Type, bytes) => {
    const view = new Type(buffer.slice(offset, offset + nodes * bytes));
    offset += nodes * bytes;
    return view;
  };
  const trees = {
    starts,
    value: at(Float32Array, 4),
    left: at(Uint32Array, 4),
    right: at(Uint32Array, 4),
    feature: at(Int16Array, 2),
    defaultLeft: at(Uint8Array, 1),
  };
  return [trees, offset];
}

const softmax = (scores) => {
  const top = Math.max(...scores);
  const powers = scores.map((s) => Math.exp(s - top));
  const total = powers.reduce((a, b) => a + b, 0);
  return powers.map((p) => p / total);
};

const linear = ({ weights, bias }, x) =>
  softmax(bias.map((b, c) => x.reduce((sum, value, i) => (value ? sum + value * weights[c][i] : sum), b)));

/** Builds the model from model.json and the unpacked trees.bin. */
export function createModel(meta, buffer) {
  let offset = 0;
  let forest;
  let booster;
  [forest, offset] = readTrees(buffer, offset, meta.rf);
  [booster, offset] = readTrees(buffer, offset, meta.xgb);
  const leaves = new Float32Array(buffer.slice(offset));
  const words = Object.keys(meta.vocabulary).length;
  const urgency = new Set(meta.urgencyWords);
  const vocabulary = new Map(Object.entries(meta.vocabulary));

  function features(message, genre) {
    const x = new Array(words + meta.mean.length + meta.genres.length).fill(0);
    const text = cleanText(message);
    const tokens = text ? text.split(' ') : [];

    for (const token of tokens) {
      const i = vocabulary.get(token);
      if (i !== undefined) x[i] += meta.idf[i];
    }
    const length = Math.hypot(...x);
    if (length) for (let i = 0; i < words; i++) x[i] /= length;

    const numbers = [
      tokens.length,
      tokens.length ? tokens.reduce((sum, t) => sum + t.length, 0) / tokens.length : 0,
      message.split('!').length - 1,
      (message.match(/\p{Nd}/gu) ?? []).length,
      tokens.filter((t) => urgency.has(t)).length,
    ];
    numbers.forEach((n, i) => {
      x[words + i] = (n - meta.mean[i]) / meta.scale[i];
    });
    const g = meta.genres.indexOf(genre);
    if (g >= 0) x[words + numbers.length + g] = 1;
    return x;
  }

  function forestShares(x) {
    const sum = [0, 0, 0];
    for (const start of forest.starts) {
      let n = start;
      while (forest.feature[n] >= 0) n = x[forest.feature[n]] <= forest.value[n] ? forest.left[n] : forest.right[n];
      for (let c = 0; c < 3; c++) sum[c] += leaves[forest.value[n] * 3 + c];
    }
    return sum.map((s) => s / forest.starts.length);
  }

  function boosterShares(x) {
    const scores = [...meta.xgb.base];
    booster.starts.forEach((start, tree) => {
      let n = start;
      while (booster.feature[n] >= 0) {
        const value = x[booster.feature[n]];
        const goLeft = value === 0 ? booster.defaultLeft[n] === 1 : value < booster.value[n];
        n = goLeft ? booster.left[n] : booster.right[n];
      }
      scores[tree % 3] += booster.value[n];
    });
    return softmax(scores);
  }

  /** Returns the chance of each class, in the order of `classes`. */
  function predict(message, genre = 'direct') {
    const trimmed = message.trim();
    const x = features(trimmed, genre);
    const x32 = x.map(Math.fround); // the tree models work with 32-bit numbers
    return linear(meta.final, [...forestShares(x32), ...boosterShares(x32), ...linear(meta.linear, x)]);
  }

  /**
   * How much each known word matters: the change in one class's chance when
   * that word is taken out of the message.
   */
  function explain(message, genre, classIndex) {
    const before = predict(message, genre)[classIndex];
    const known = [...new Set(cleanText(message).split(' '))].filter((w) => vocabulary.has(w)).slice(0, 60);
    return known
      .map((word) => {
        const without = message.replace(new RegExp(`(?<![a-z])${word}(?![a-z])`, 'gi'), ' ');
        return { word, change: before - predict(without, genre)[classIndex] };
      })
      .sort((a, b) => Math.abs(b.change) - Math.abs(a.change));
  }

  return { classes: meta.classes, genres: meta.genres, predict, explain };
}

/** Downloads the model. `base` is the folder that holds model.json. */
export async function loadModel(base) {
  const get = async (name) => {
    const response = await fetch(new URL(name, base));
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    return response;
  };
  const [meta, packed] = await Promise.all([get('model.json').then((r) => r.json()), get('trees.bin.gz').then((r) => r.arrayBuffer())]);
  // Some servers unpack .gz files on their own, so look before unpacking.
  const start = new Uint8Array(packed, 0, 2);
  const isPacked = start[0] === 0x1f && start[1] === 0x8b;
  const buffer = isPacked
    ? await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
    : packed;
  return createModel(meta, buffer);
}
