import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const require = createRequire(resolve('package.json'));
const { Counter } = await import(pathToFileURL(require.resolve('lexcount-native')));
const [model, cache, request] = process.argv.slice(2);
let counter;
try {
  counter = new Counter(model, { cache });
  console.log(JSON.stringify(counter.count(JSON.parse(request))));
} catch (error) {
  console.error(error.message);
  process.exitCode = 42;
} finally {
  counter?.close();
}
