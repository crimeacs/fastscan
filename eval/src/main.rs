//! Times `join` once per repeat and checks its output against complete ground truth.
//! judge DIR SET REPS -> "ms gcyc recall", or exits 1 with a reason.
mod counters;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let read = |end: &str| std::fs::read(format!("{}/{}.{end}", a[1], a[2])).expect("evaluation data");
    let data = read("fp");
    let truth: Vec<(u32, u32, u32)> = read("truth").as_chunks::<12>().0.iter()
        .map(|t| { let w = |k: usize| u32::from_le_bytes(t[k..k + 4].try_into().unwrap()); (w(0), w(4), w(8)) }).collect();
    let (mut ms, mut gcyc, mut recall) = (f64::MAX, f64::MAX, 1f64);
    for _ in 0..a[3].parse::<usize>().unwrap() {
        let mark = counters::mark();
        let mut got = fastscan::join::join(&data, 115, 5, 8);
        let cost = mark.cost();
        ms = ms.min(cost.secs * 1e3);
        gcyc = gcyc.min(cost.cycles / 1e9);
        got.sort_unstable();
        if got.windows(2).any(|w| w[0] == w[1]) { fail("a pair is listed twice") }
        // Both lists are sorted, so every returned pair must appear in one pass over the truth.
        let mut at = truth.iter();
        for pair in &got {
            if !at.any(|t| t == pair) { fail(&format!("{pair:?} is not a correct pair")) }
        }
        recall = recall.min(got.len() as f64 / truth.len() as f64);
    }
    if recall < 0.99 { fail(&format!("recall {recall:.4} is below 0.99 on {}", a[2])) }
    println!("{ms:.1} {gcyc:.3} {recall:.4}");
}

fn fail(why: &str) -> ! {
    eprintln!("REJECTED: {why}");
    std::process::exit(1)
}
