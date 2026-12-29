import assert from 'node:assert/strict';
import test from 'node:test';
import {readFileSync} from 'node:fs';
import {sortedAerialSites} from '../staging/feature_web/aerial.js';
test('V7 default and experimental ranking retain the same physical sites',()=>{
 const sites=[{properties:{original_v7_rank:1,experimental_rank:2,label:0}},{properties:{original_v7_rank:2,experimental_rank:1,label:1}}];
 assert.equal(sortedAerialSites(sites,'v7',1)[0],sites[0]);
 assert.equal(sortedAerialSites(sites,'v10',1)[0],sites[1]);
 sites[0].properties.label=1;sites[1].properties.label=0;
 assert.equal(sortedAerialSites(sites,'v10',1)[0],sites[1]);
 assert.equal(sortedAerialSites(sites,'v10',125).length,2);
});
test('Aerial option, original default and export controls are present',()=>{
 const html=readFileSync(new URL('../staging/feature_web/index.html',import.meta.url),'utf8');
 assert.match(html,/id="aerialModel"><option value="v7">Frozen v7/);
 assert.match(html,/Aerial Imagery \+ Terrain \(v10\)/);
 assert.match(html,/id="aerialCSV"/);assert.match(html,/id="aerialGeoJSON"/);
});
test('V10.1 option preserves V7 default and uses experimental order',()=>{
 const html=readFileSync(new URL('../staging/feature_web/index.html',import.meta.url),'utf8');
 assert.match(html,/V10.1 — Retrained Aerial \+ Terrain/);
 const sites=[{properties:{original_v7_rank:1,experimental_rank:2}},{properties:{original_v7_rank:2,experimental_rank:1}}];
 assert.equal(sortedAerialSites(sites,'v10_1',1)[0],sites[1]);
});
test('V11 option retains V7 default and labels its pending import',()=>{
 const html=readFileSync(new URL('../staging/feature_web/index.html',import.meta.url),'utf8');
 assert.match(html,/V11 — Region 8 Image \+ Terrain/);
 assert.match(html,/V11 requires an imported HPC checkpoint/);
 const source=readFileSync(new URL('../staging/feature_web/aerial.js',import.meta.url),'utf8');
 assert.match(source,/loadedModel=\$\('aerialModel'\).value==='v7'\?'v10':\$\('aerialModel'\).value/);
});
