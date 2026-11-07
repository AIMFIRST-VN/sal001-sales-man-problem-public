// New maps with hidden pattern types; the answer key goes to a separate file.
const fs = require('fs');
const src = fs.readFileSync(__dirname + '/patterns.js', 'utf8');
const gen = new Function('require', '__dirname', src.replace(/const kinds[\s\S]*$/, 'return gen;'))(require, __dirname);
const kinds = ['uniform', 'ring', 'two-rings', 'clusters', 'grid', 'lines', 'ring+clusters', 'grid+blob', 'lines+clusters'];
const r = require('../src/engine.js').rng(424242);
const picks = [];
for (let i = 0; i < 12; i++) picks.push(kinds[Math.floor(r() * kinds.length)]);
const maps = picks.map((k, i) => ({ id: `map${String(i + 1).padStart(2, '0')}`, n: 100, cities: gen(k, 500 + i) }));
fs.writeFileSync(__dirname + '/blind/maps.json', JSON.stringify(maps));
fs.writeFileSync(__dirname + '/blind/.answers.json', JSON.stringify(Object.fromEntries(maps.map((m, i) => [m.id, picks[i]]))));
console.log('made', maps.length, 'maps');
