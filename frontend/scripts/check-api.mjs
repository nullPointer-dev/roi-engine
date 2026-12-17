// The generated API types must match openapi.json, which a backend test keeps
// matching the API. Regenerate with `npm run gen:api` after `make openapi`.
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const root = new URL("..", import.meta.url).pathname;
const out = join(mkdtempSync(join(tmpdir(), "roi-api-")), "schema.gen.ts");
execFileSync(join(root, "node_modules/.bin/openapi-typescript"), ["openapi.json", "-o", out], {
  cwd: root,
  stdio: "ignore",
});
if (readFileSync(out, "utf8") !== readFileSync(join(root, "src/api/schema.gen.ts"), "utf8")) {
  console.error("src/api/schema.gen.ts is stale: run `npm run gen:api`");
  process.exit(1);
}
console.log("api types: current");
