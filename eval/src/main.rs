//! Times `join` once per repeat and checks its output against complete ground truth.
//! judge DIR SET REPS -> "ms gcyc recall recall-of-isolated-pairs", or exits 1 with a reason.
//! A pair is isolated if no other true pair lies within two rows of it on both sides.
mod counters;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let read = |end: &str| std::fs::read(format!("{}/{}.{end}", a[1], a[2])).expect("evaluation data");
    let data = read("fp");
    let truth: Vec<(u32, u32, u32)> = read("truth").as_chunks::<12>().0.iter()
        .map(|t| { let w = |k: usize| u32::from_le_bytes(t[k..k + 4].try_into().unwrap()); (w(0), w(4), w(8)) }).collect();
    let alone = read("alone");
    let isolated = alone.iter().filter(|&&a| a == 1).count() as f64;
    // The least of not a number and a number is the number.
    let (mut ms, mut gcyc, mut recall, mut lone) = (f64::MAX, f64::NAN, 1f64, 1f64);
    for _ in 0..a[3].parse::<usize>().unwrap() {
        let mark = counters::mark();
        let mut got = fastscan::join::join(&data, 115, 5, 8);
        let cost = mark.cost();
        ms = ms.min(cost.secs * 1e3);
        gcyc = gcyc.min(cost.cycles / 1e9);
        got.sort_unstable();
        if got.windows(2).any(|w| w[0] == w[1]) { fail("a pair is listed twice") }
        // Both lists are sorted, so every returned pair must appear in one pass over the truth.
        let mut at = truth.iter().zip(&alone);
        let mut hits = 0;
        for pair in &got {
            match at.find(|t| t.0 == pair) {
                Some(t) => hits += *t.1 as usize,
                None => fail(&format!("{pair:?} is not a correct pair")),
            }
        }
        lone = lone.min(hits as f64 / isolated);
        recall = recall.min(got.len() as f64 / truth.len() as f64);
    }
    if recall < 0.99 { fail(&format!("recall {recall:.4} is below 0.99 on {}", a[2])) }
    // Small sets have few isolated pairs, so chance needs more room there.
    let floor = if isolated > 5000.0 { 0.978 } else { 0.96 };
    if lone < floor { fail(&format!("recall of isolated pairs {lone:.4} is below {floor} on {}", a[2])) }
    println!("{ms:.1} {gcyc:.3} {recall:.4} {lone:.4}");
}

fn fail(why: &str) -> ! {
    eprintln!("REJECTED: {why}");
    std::process::exit(1)
}
