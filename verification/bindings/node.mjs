import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const require = createRequire(resolve('package.json'));
const { Counter } = await import(pathToFileURL(require.resolve('lexcount-native')));
const [model, cache, request] = process.argv.slice(2);
let counter;
try {
  counter = new Counter(model, { cache });
  const p = JSON.parse(request);
  const value = counter.count(p);
  if (['fits', 'truncate', 'chunks'].includes(p.op)) {
    assert.deepEqual(counter[p.op](p.text, p.budget), value);
  } else if (p.op === 'token_spans') {
    assert.deepEqual(counter.tokenSpans(p.text), value);
  } else if (p.op === 'text') {
    assert.deepEqual(counter.textBatch(['', p.text]), [0, value.tokens]);
  }
  console.log(JSON.stringify(value));
} catch (error) {
  console.error(error.message);
  process.exitCode = 42;
} finally {
  counter?.close();
}
