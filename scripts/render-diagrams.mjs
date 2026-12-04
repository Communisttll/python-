// Uses an existing @viz-js/viz module; no installation or network is required.
import { readFile, writeFile, readdir } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const moduleLocation = process.argv[2] || '@viz-js/viz';
const { instance } = await import(moduleLocation);
const viz = await instance();
const directory = join(root, 'diagrams');
for (const name of (await readdir(directory)).filter(name => name.endsWith('.dot')).sort()) {
  const dot = await readFile(join(directory, name), 'utf8');
  const svg = viz.renderString(dot, { format: 'svg', engine: 'dot' });
  await writeFile(join(directory, name.replace(/\.dot$/, '.svg')), svg, 'utf8');
  process.stdout.write(`Rendered ${name.replace(/\.dot$/, '.svg')}\n`);
}
