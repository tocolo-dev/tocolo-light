import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
// Resolve the installed package from the caller's clean consumer directory.
const require = createRequire(resolve('package.json'));
const { Counter } = await import(pathToFileURL(require.resolve('lexcount-native')));
const c = new Counter('gpt-4o', { exactText: true });
for (const text of ['', 'hello world', 'a\0b', '🧪 فارسی']) {
  assert.deepEqual(c.text(text), c.count({op:'text', text}));
}
assert.equal(c.text('hello world').tokens, 2);
assert.equal(c.image(1024, 1024, 'high').tokens, 765);
c.close();
c.close();
assert.throws(() => c.text('closed'), /closed/);
assert.throws(() => new Counter('invented'), /unknown model/);
const claude = new Counter('claude-opus-5-5');
const profile = { model:'claude-opus-5-5', method:claude.text('').method, observed_tokens:5, proxy_tokens:2 };
assert.equal(claude.text('a', profile).tokens, 3);
claude.close();
console.log('Node native binding passed');
