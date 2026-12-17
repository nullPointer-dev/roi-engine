// Hallmark floor, checked in code: components and pages hold no literal colours or
// fonts (every one is a token), and copy holds no em or en dashes or middle dots.
// The theme file (src/styles/coral.css) is where literals live, so it is not scanned.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";

const root = new URL("..", import.meta.url).pathname;
const SKIP = new Set(["schema.gen.ts"]);
const CHECKS = [
  [/#[0-9a-fA-F]{3,8}\b(?![-\w])/, "a literal hex colour"],
  [/\b(?:rgba?|hsla?|oklch|oklab|lab|lch|color-mix)\(/, "a literal colour function"],
  [/font-?family\s*:\s*["'`]/i, "a literal font"],
  [/[–—]/, "an en or em dash in copy"],
  [/·/, "a middle dot in copy"],
];

function* files(dir) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) {
      if (name !== "test") yield* files(path);
    } else if (/\.(tsx?|css)$/.test(name) && !SKIP.has(name) && !/\.test\.tsx?$/.test(name)) {
      yield path;
    }
  }
}

const problems = [];
for (const dir of ["src/components", "src/pages", "src/lib", "src/App.tsx"]) {
  const full = join(root, dir);
  let list;
  try {
    list = statSync(full).isDirectory() ? [...files(full)] : [full];
  } catch {
    continue;
  }
  for (const path of list) {
    readFileSync(path, "utf8")
      .split("\n")
      .forEach((line, i) => {
        for (const [re, what] of CHECKS) {
          if (re.test(line)) problems.push(`${relative(root, path)}:${i + 1}: ${what}`);
        }
      });
  }
}
if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
console.log("tokens: no literal colours or fonts, no dashes or middle dots in copy");
