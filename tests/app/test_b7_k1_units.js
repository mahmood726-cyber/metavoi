'use strict';
// B7 K1: value of information is on the scale of the effect measure (for dat.egger2001, the log odds ratio),
// not money. The page labelled it in dollars ("$5.1K") and subtracted a money trial cost from it.
// Requirement: with no monetary value per unit of benefit (lambda), values are shown in effect units, with no
// currency symbol, and no trial-cost comparison or verdict is made; with lambda, money values are lambda x the
// effect-scale values, and the trial comparison uses them. lambda = 1 reproduces the earlier numbers exactly.
const assert = require('node:assert/strict');
const {runPage} = require('./page_harness');
const base = {theta:-0.852,se:0.198,tau2:0.153,k:15,withinVar:60.526343,mcid:Math.log(0.95),population:100000,horizon:10,cost:2000,discount:0.035};
const run = inputs => runPage({inputs:{...base,...inputs}});
const shown = r => Object.values(r.cards).join(' ') + ' ' + r.report_text;
const tests = [
 ['K1a no currency symbol on effect-scale values', async()=>{
   const r = await run({});
   assert.doesNotMatch(shown(r), /\$/, 'a dollar sign is shown');
   assert.match(r.cards['evpi-stats'], /effect units/, 'EVPI card does not name its unit');
 }],
 ['K1b without lambda no trial-cost verdict and no net benefit', async()=>{
   const r = await run({});
   assert.doesNotMatch(r.cards['evsi-verdict'], /Cost-Effective|Worthwhile/, 'a verdict compares effect units with money');
   assert.equal(r.report_json.results.evsi.netBenefit, null, 'net benefit computed without lambda');
 }],
 ['K1c with lambda the money values are lambda times the effect-scale values', async()=>{
   const a = await run({lambda:''}), b = await run({lambda:'3'});
   assert.ok(Math.abs(b.report_json.results.evpi.populationValue - 3 * a.report_json.results.evpi.population) <= 0.031, 'EVPI not scaled by lambda');
   assert.match(b.cards['evpi-stats'], /\(money\)/, 'money EVPI not labelled as money');
   const o = b.report_json.results.evsi;
   assert.ok(Number.isFinite(o.netBenefit), 'no net benefit with lambda');
   assert.ok(Math.abs(o.netBenefit - (o.evsiValue - o.trialCost)) <= 0.011, 'net benefit is not money EVSI minus cost');
   assert.ok(Math.abs(o.evsiValue - 3 * o.evsiPopulation) <= 0.031, 'money EVSI is not lambda x effect-scale EVSI');
 }]
];
(async()=>{let failures=0;for(const [name,test] of tests){try{await test();console.log('PASS '+name);}catch(e){failures++;console.log('FAIL '+name+': '+e.message.split('\n')[0]);}}process.exitCode=failures?1:0;})();
