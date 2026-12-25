//! cost FILE D REPEATS: runs the live rule over a file of rows; measured from outside with /usr/bin/time -l.
use rule::live::{Live, Prior};
fn main() {
    let a: Vec<String> = std::env::args().collect(); let d: usize = a[2].parse().unwrap(); let k: usize = a[3].parse().unwrap();
    let x: Vec<f32> = std::fs::read(&a[1]).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(); let mut g = 0;
    for _ in 0..k { let mut l = Live::new(&Prior { mean: vec![0.0; d], far: 0.0, spread: 0.2 }, 0.5); for r in x.chunks_exact(d) { l.push(r); } g = l.groups(); }
    println!("{} rows, {g} groups", x.len() / d);
}
