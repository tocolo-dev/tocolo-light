# Tocolo for Node.js

Install the `tocolo-native` archive for your operating system and CPU with
`npm install ./path/to/archive.tgz`. It includes the Rust library, TypeScript
declarations and the GPT-4o tokenizer. Use an ES module with Node.js 22 or newer.

```js
import { Counter } from "tocolo-native";

const counter = new Counter("gpt-4o", { exactText: true });
try {
  const counts = counter.textBatch(["hello world", ""]);
  console.log(counts[0], counts[1]); // 2 0
} finally {
  counter.close();
}
```

Keep the counter open across requests and close it at shutdown. Calls are
synchronous. For large batches on a server, create the counter in a worker thread.

`exactText: true` rejects raw text estimates. To allow estimates, omit that option
and check `quality` and `method` on the object returned by `counter.text(text)`.
Chat formatting, tools and media can add tokens to a provider's total.
