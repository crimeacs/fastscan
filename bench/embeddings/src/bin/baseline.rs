use fastscan::{alike,par,simd::shared,encode::{adapt_sparse_bytes,fly_f32}};
use std::{fs,collections::HashSet};
#[path = "../../../../eval/src/counters.rs"] mod counters;
use counters::{Cost,mark};
fn exact(r:&[[u8;256]],least:f64,th:usize)->Vec<(u32,u32)>{let ones:Vec<u32>=r.iter().map(|x|shared(x,x)).collect();
 par::jobs(r.len(),th,||(),|_,i|{let mut v=vec![];for j in i+1..r.len(){let b=shared(&r[i],&r[j]);if b as f64>=least*(ones[i]+ones[j]-b) as f64-1e-9{v.push((i as u32,j as u32))}}v}).into_iter().flatten().collect()}
fn main(){let a:Vec<String>=std::env::args().collect();let d:usize=a[2].parse().unwrap();let th=7;
 let mut v:Vec<f32>=fs::read(&a[1]).unwrap().as_chunks::<4>().0.iter().map(|b|f32::from_le_bytes(*b)).collect();let n=v.len()/d;
 let mut m=vec![0f64;d];for r in v.chunks(d){for k in 0..d{m[k]+=r[k] as f64/n as f64}} for r in v.chunks_mut(d){for k in 0..d{r[k]-=m[k] as f32}}
 let l:Vec<u32>=fs::read(&a[3]).unwrap().as_chunks::<4>().0.iter().map(|b|u32::from_le_bytes(*b)).collect();
 let same:Vec<(u32,u32)>=l.chunks(3).filter(|x|x[2]==1).map(|x|(x[0],x[1])).collect();
 for code in ["1-bit","fly"]{let rows:Vec<[u8;256]>=v.chunks(d).map(|r|if code=="fly"{fly_f32(r)}else{let b:Vec<u8>=r.chunks(8).map(|c|c.iter().enumerate().fold(0,|b,(k,&x)|b|((x>0.) as u8)<<k)).collect();adapt_sparse_bytes(&b)}).collect();
  let mut s:Vec<f64>=same.iter().map(|&(i,j)|{let(a,b)=(&rows[i as usize],&rows[j as usize]);let k=shared(a,b);k as f64/(shared(a,a)+shared(b,b)-k) as f64}).collect();s.sort_by(f64::total_cmp);let t=s[s.len()/10];
  let(mut te,mut tf)=(vec![],vec![]);let(mut e,mut f)=(vec![],vec![]);
  for _ in 0..5{let m=mark();e=exact(&rows,t,th);te.push(m.cost());let m=mark();f=alike::alike(rows.as_flattened(),t,th).into_iter().map(|x|(x.0,x.1)).collect();tf.push(m.cost())}
  let mid=|t:&[Cost],f:fn(&Cost)->f64|{let mut x:Vec<f64>=t.iter().map(f).collect();x.sort_by(f64::total_cmp);(x[2]/1e9,x[0]/1e9,x[4]/1e9)};
  let((ec,el,eh),(fc,fl,fh),ei,fi)=(mid(&te,|c|c.cycles),mid(&tf,|c|c.cycles),mid(&te,|c|c.instructions).0,mid(&tf,|c|c.instructions).0);
  let(e,f):(HashSet<_>,HashSet<_>)=(e.into_iter().collect(),f.into_iter().collect());let rc=|x:&HashSet<(u32,u32)>|same.iter().filter(|p|x.contains(p)).count() as f64/same.len() as f64;
  println!("{code} limit {t:.3} | every pair: {ec:.2} Gcycles ({el:.2}-{eh:.2}) {ei:.2} Ginstructions duplicates {:.3} pairs {} | fastscan: {fc:.2} Gcycles ({fl:.2}-{fh:.2}) {fi:.2} Ginstructions duplicates {:.3} pairs {} | fastscan finds {:.4} of exact",rc(&e),e.len(),rc(&f),f.len(),e.intersection(&f).count() as f64/e.len() as f64)}
}
