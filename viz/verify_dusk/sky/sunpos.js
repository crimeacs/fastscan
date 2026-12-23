const fs=require('fs');const window={};eval(fs.readFileSync('/Users/artemii/Documents/fastscan/viz/data/dusk_source.js','utf8'));const C=window.CRACK;
const S0=1543209050,SOL=88775.244,rad=Math.PI/180;
const src=fs.readFileSync('../../dusk-source.html','utf8');const a=src.indexOf('const sunAz='),b=src.indexOf('// x east, y up');
const {sun,sunAz}=eval('(()=>{'+src.slice(a,b)+';return{sun,sunAz}})()');
const out=[...C.det.map(d=>[d[0],0]),...C.site.kb.map(s=>[s,1])].map(([s,k])=>{const v=sun(s);return[s,k,Math.asin(v[1])/rad,sunAz(v)]});fs.writeFileSync('sunjs.json',JSON.stringify(out));
// is the azimuth corridor just season + clock time?
const m=out.filter(o=>o[1]==0);let n=0,t=0;const all=[];for(let s=76;s<1440;s++){const near=m.some(o=>Math.abs(o[0]-s)<4);if(!near)continue;for(const h of[16.6,17,17.4,17.8,18.2,18.5]){const v=sun(s+h/24),z=sunAz(v);t++;if(z>=282.8&&z<=295.5)n++}}
console.log('season sols any evening time in corridor',n,t);const al=m.map(o=>o[2]);console.log('main alt',Math.min(...al),Math.max(...al),al.filter(x=>x>0).length,'az',Math.min(...m.map(o=>o[3])),Math.max(...m.map(o=>o[3])));const B=out.filter(o=>o[1]);console.log('B alt',Math.min(...B.map(o=>o[2])),Math.max(...B.map(o=>o[2])),B.filter(o=>o[2]>0).length)
