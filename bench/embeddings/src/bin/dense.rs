//! Checks that `encode::Dense` gives the bits of `bench/llm/src/turn.rs`, and counts its cycles. Usage: dense VECTORS.f32 DIMS
use fastscan::encode::{Dense, mean};
#[path = "../../../../eval/src/counters.rs"] #[allow(dead_code)] mod counters;
#[path = "../../../llm/src/turn.rs"] #[allow(dead_code)] mod turn;
fn main() {
    let a: Vec<String> = std::env::args().collect(); let d: usize = a[2].parse().unwrap();
    let v: Vec<f32> = std::fs::read(&a[1]).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let old = turn::Code::turn(d, 2); let mut s = old.scratch(); let m = mean(&v, d);
    for (name, code) in [("plain", Dense::new(d)), ("centred", Dense::centred(m.clone()))] {
        let t = counters::mark(); let rows = code.rows(&v, 7); let c = t.cost();
        let same = v.chunks(d).zip(&rows).filter(|(x, r)| { let y: Vec<f32> = if name == "plain" { x.to_vec() } else { x.iter().zip(&m).map(|(x, m)| x - m).collect() }; old.row(&y, &mut s) == **r }).count();
        println!("{name}: {same} of {} rows equal, {:.0} cycles and {:.0} instructions a row", rows.len(), c.cycles / rows.len() as f64, c.instructions / rows.len() as f64);
    }
}
