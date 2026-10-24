'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {runPage, pageFilename} = require('./page_harness');
const base = {theta:-0.3,se:0.1,tau2:0.01,k:13,withinVar:0.0441,mcid:-0.2,population:1000000,horizon:20,cost:500,discount:0.035};
const run = inputs => runPage({inputs:{...base,...inputs}});
const entropy = p => p<=0 || p>=1 ? 0 : -p*Math.log2(p)-(1-p)*Math.log2(1-p);
// Independent normal CDF: integrate the density by composite Simpson quadrature.
function phi(z) {
  if(z<=-9) return 0; if(z>=9) return 1;
  const n=4096, a=-10, step=(z-a)/n;
  let sum=0;
  for(let i=0;i<=n;i++) sum+=(i===0||i===n?1:i%2?4:2)*Math.exp(-0.5*(a+i*step)**2)/Math.sqrt(2*Math.PI);
  return Math.min(1,Math.max(0,sum*step/3));
}
const tests = [
 ['T1 normal CDF accuracy',async()=>{
   for(const [z,p] of [[Math.SQRT1_2,0.76024993890652326],[-1.5,0.066807201268858057],[2.2,0.98609655248650141]]) {
     const r=await run({mcid:z===Math.SQRT1_2?-0.2:base.theta+z*Math.sqrt(0.02)});
     const actual=r.plots['chart-entropy-reduction'].layout.shapes[0].y0;
     assert.ok(Math.abs(actual-entropy(p))<1e-12,'entropy differs at z='+z+': '+actual+' vs '+entropy(p));
   }
 }],
 ['T2 scientific population',async()=>{for(const [population,expected] of [['1e6',1000000],['2.5e5',250000]]) {const r=await run({population});assert.ok(r.alerts.length || r.report_json.inputs.population===expected,'population '+population+' parsed incorrectly');}}],
 ['T3 horizon validation',async()=>{const a=await run({horizon:'0.5'}),b=await run({horizon:'2.5'});assert.ok(a.alerts.some(x=>x.includes('at least 1 year')));assert.ok(b.report_json && !b.alerts.length);}],
 ['T4 zero heterogeneity EVPPI',async()=>{const r=await run({tau2:'0'}),t=r.plots['chart-evppi'].traces[0];assert.equal(t.x[t.y.indexOf('Heterogeneity (tau2)')],0);}],
 ['T5 study sizes and variance units',async()=>{
   const a=await runPage({mode:'study',inputs:{...base,studydata:'-0.9, 0.04, 400, A\n-0.4, 0.02, 900, B\n-0.6, 0.09, 150, C'}});
   const b=await runPage({mode:'study',inputs:{...base,studydata:'-0.9, 0.04, A\n-0.4, 0.02, B'}});
   const expected=1450/(1/0.04+1/0.02+1/0.09);
   assert.ok(Math.abs(a.report_json.inputs.withinVar/expected-1)<1e-12,'incorrect per-patient variance');
   assert.ok(b.alerts.some(x=>x.includes('study sizes')));
 }],
 ['T6 per-patient variance label',async()=>{const html=fs.readFileSync(pageFilename,'utf8');assert.match(html.match(/<label for="inp-within-var">([^<]*)<\/label>/)[1],/per-patient/i);}],
 ['T7 entropy preposterior variance',async()=>{
   const html=fs.readFileSync(pageFilename,'utf8');
   const match=html.match(/  function xoshiro128ss\(seed\) \{[\s\S]*?return \{ next, nextGaussian \};\s*\}/);
   assert.ok(match,'Page PRNG function not found');
   const factory=vm.runInNewContext('('+match[0]+')');
   const rng=factory(42+60);
   const theta=-0.3, se=0.3, tau2=0, withinVar=4, mcid=-0.2;
   const trialSizes=[25,50,100,200,500,1000,2000,5000];
   const priorVar=se**2+tau2;
   // One continuous stream: 500 normals per size, in chart order.
   const expected=trialSizes.map(n=>{
     const trialVar=withinVar/n;
     const priorPrec=1/priorVar, trialPrec=1/trialVar;
     const postPrec=priorPrec+trialPrec, postSD=Math.sqrt(1/postPrec);
     let sum=0;
     for(let i=0;i<500;i++) {
       const z=rng.nextGaussian();
       const yNew=theta+Math.sqrt(trialVar+se**2+tau2)*z;
       const postMean=(priorPrec*theta+trialPrec*yNew)/postPrec;
       sum+=entropy(phi((mcid-postMean)/postSD));
     }
     return sum/500;
   });
   const r=await run({theta,se,tau2,withinVar,mcid});
   const trace=r.plots['chart-entropy-reduction'].traces[1];
   assert.deepEqual(trace.x,trialSizes);
   assert.equal(trace.y.length,8);
   const mismatches=[];
   for(let i=0;i<8;i++) {
     if(!(Math.abs(trace.y[i]-expected[i])<=1e-9))
       mismatches.push('N='+trialSizes[i]+': '+trace.y[i]+' vs '+expected[i]);
   }
   assert.equal(mismatches.length,0,'residual entropy mismatches: '+mismatches.join('; '));
 }]
];
(async()=>{let failures=0;for(const [name,test] of tests){try{await test();console.log('PASS '+name);}catch(e){failures++;console.log('FAIL '+name+': '+e.message);}}process.exitCode=failures?1:0;})();
