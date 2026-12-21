import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

const html=readFileSync(new URL('../staging/feature_web/index.html',import.meta.url),'utf8');
const app=readFileSync(new URL('../staging/feature_web/app.js',import.meta.url),'utf8');
const review=readFileSync(new URL('../staging/feature_web/review.js',import.meta.url),'utf8');
const server=readFileSync(new URL('./serve_feature_staging.py',import.meta.url),'utf8');

test('evidence review workspace is staging-only and discoverable',()=>{
  assert.match(html,/data-workspace="review"/);
  assert.match(html,/Region 8 Candidate Review/);
  assert.match(app,/setupRegion8Review/);
  assert.match(server,/region8-review\/decision/);
});

test('review form records evidence provenance and never treats model confidence as truth',()=>{
  assert.match(html,/Priority supports inspection planning; it is not a predicted label/);
  assert.match(review,/evidence_reference/);
  assert.match(review,/survey_completeness_reference/);
  assert.match(review,/Model files and rankings were not changed/);
  assert.match(review,/verified_non_culvert/);
  assert.match(review,/uncertain/);
});

test('targeted field campaign is available without changing model defaults',()=>{
  assert.match(html,/Show 32-site field campaign/);
  assert.match(review,/region8-field-campaign/);
  assert.match(review,/evidence collection only/);
  assert.match(app,/activeWorkspace='predictions'/);
});
