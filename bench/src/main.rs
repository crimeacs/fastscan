#[path = "../../src/par.rs"] mod par;
#[allow(dead_code)] #[path = "../../src/search.rs"] mod search;
mod counters;
mod exact;
use counters::{mark, Cost};

fn median(mut v: Vec<Cost>) -> Cost { v.sort_by(|a, b| a.secs.total_cmp(&b.secs)); v[v.len() / 2] }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    match a[1].as_str() {
        #[cfg(target_arch = "aarch64")]
        "calibrate" => {
            let m = mark();
            // 1e9 dependent adds: exactly one cycle each.
            let mut x = 1u64;
            for _ in 0..100_000_000u64 { unsafe { std::arch::asm!("add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", x = inout(reg) x) } }
            let c = m.cost();
            println!("{x} expected 1.000e9 cycles, got {:.3e}; {:.2} GHz; instr {:.3e}; P share {:.3}", c.cycles, c.cycles / c.secs / 1e9, c.instructions, c.pcycles / c.cycles);
        }
        "phases" => {
            // phases FILE TABLES HASHES THREADS REPS
            let data = std::fs::read(&a[2]).unwrap();
            let p = search::Params { bits: 2048, tables: n(3), hashes: n(4), votes: 2, near: 5, seed: 117649, threads: n(5) };
            let count = data.len() / 256;
            let mut all = [const { Vec::new() }; 3];
            let (mut pairs, mut coll) = (0, 0); let mut checks = Vec::new();
            for _ in 0..n(6) {
                let m = mark(); let k = search::keys(&data, &p); all[0].push(m.cost());
                let m = mark(); let t = search::index(&k, &p); all[1].push(m.cost());
                let m = mark(); let f = search::tally(&t, count, &p, None); all[2].push(m.cost());
                pairs = f.pairs; coll = f.collisions;
                let m = mark(); let c = search::Check::new(&data, 115, &p); std::hint::black_box(search::tally(&t, count, &p, Some(&c)).pairs); checks.push(m.cost());
            }
            println!("n={count} t={} k={} threads={} pairs={pairs} collisions={coll}", p.tables, p.hashes, p.threads);
            let units = [("hash", (count * p.tables * p.hashes) as f64, "min/max value"), ("buckets", (count * p.tables) as f64, "key"), ("tally", coll as f64, "collision")];
            let (mut total, mut hb) = (0.0, 0.0);
            for (v, (name, unit, what)) in all.into_iter().zip(units) {
                let c = median(v); if name != "tally" { hb += c.secs } total += c.secs;
                println!("{name:8} {:7.1} ms {:7.3} Gcyc IPC {:.2} P-share {:.2}  {:7.2} cyc/{what}  {:.2} instr/{what}  busy cores {:.1}", c.secs * 1e3, c.cycles / 1e9, c.instructions / c.cycles, c.pcycles / c.cycles, c.cycles / unit, c.instructions / unit, c.cycles / c.secs / 3.2e9);
            }
            let c = median(checks);
            println!("tally+v  {:7.1} ms {:7.3} Gcyc IPC {:.2}  {:.2} cyc/candidate", c.secs * 1e3, c.cycles / 1e9, c.instructions / c.cycles, c.cycles / pairs as f64);
            println!("total    {:7.1} ms unverified, {:.1} verified", total * 1e3, (hb + c.secs) * 1e3);
        }
        "exact" => {
            // exact FILE LEAST THREADS REPS [OUT]
            let data = std::fs::read(&a[2]).unwrap(); let count = (data.len() / 256) as f64;
            let every = a.get(7).map_or(1, |v| v.parse().unwrap());
            let mut costs = Vec::new(); let mut last = Vec::new(); let mut full = 0;
            for _ in 0..n(5) { let m = mark(); (last, full) = exact::pairs(&data, n(3) as u32, 5, n(4), every); costs.push(m.cost()) }
            let c = median(costs); let all = count * count / 2.0;
            println!("exact least={} pairs={} {:.3} s  {:.2} cyc/pair IPC {:.2}  second half read for {:.2}% of pairs", n(3), last.iter().map(Vec::len).sum::<usize>(), c.secs, c.cycles / all, c.instructions / c.cycles, full as f64 / all * 100.0);
            if let Some(path) = a.get(6) {
                let mut v: Vec<_> = last.into_iter().flatten().collect(); v.sort_unstable();
                std::fs::write(path, v.iter().flat_map(|t| [t.0, t.1, t.2]).flat_map(u32::to_le_bytes).collect::<Vec<u8>>()).unwrap();
            }
        }
        "truth" => {
            // truth FILE LEAST THREADS OUT: all pairs, and which are isolated (no other within two rows on both sides)
            let data = std::fs::read(&a[2]).unwrap();
            let mut v: Vec<_> = exact::pairs(&data, n(3) as u32, 5, n(4), 1).0.into_iter().flatten().collect(); v.sort_unstable();
            let near = |i: u32, j: u32| (-2..=2).any(|x| (-2..=2).any(|y| (x, y) != (0, 0) && {
                let (i, j) = (i.wrapping_add_signed(x), j.wrapping_add_signed(y));
                v.binary_search_by(|t| (t.0, t.1).cmp(&(i, j))).is_ok()
            }));
            let alone: Vec<u8> = v.iter().map(|t| !near(t.0, t.1) as u8).collect();
            println!("{}: {} pairs, {} isolated", a[5], v.len(), alone.iter().filter(|&&a| a == 1).count());
            std::fs::write(format!("{}.alone", a[5]), alone).unwrap();
            std::fs::write(format!("{}.truth", a[5]), v.iter().flat_map(|t| [t.0, t.1, t.2]).flat_map(u32::to_le_bytes).collect::<Vec<u8>>()).unwrap();
        }
        "join" => {
            // join FILE TRUTH LEAST THREADS REPS TABLES,HASHES,VOTES...
            let data = std::fs::read(&a[2]).unwrap(); let least = n(4) as u32;
            let truth: Vec<u32> = std::fs::read(&a[3]).unwrap_or_default().chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let truth: std::collections::HashSet<(u32, u32)> = truth.chunks(3).filter(|t| t[2] >= least).map(|t| (t[0], t[1])).collect();
            let sampled = a[3].contains("hec3") || a[3].contains("all9");
            let sweep: Vec<Vec<usize>> = a[7..].iter().map(|c| c.split(',').map(|v| v.parse().unwrap()).collect()).collect();
            for c in sweep {
                let p = search::Params { bits: 2048, tables: c[0], hashes: c[1], votes: c[2] as u8, near: 5, seed: 117649, threads: n(5) };
                let mut costs = Vec::new(); let mut last = search::Found { records: Vec::new(), pairs: 0, collisions: 0 }; let mut coll = 0;
                for _ in 0..n(6) {
                    let m = mark();
                    let f = search::search_exact(&data, &search::keys(&data, &p), least, &p);
                    costs.push(m.cost()); coll = f.collisions; last = f;
                }
                let c = median(costs); let found = last.pairs; let last = decode(&last.records);
                if !truth.is_empty() { for t in &last { assert!(t.2 >= least && (truth.contains(&(t.0, t.1)) || sampled)) } }
                let hit = last.iter().filter(|t| truth.contains(&(t.0, t.1))).count();
                println!("t={:<4} k={} v={}  {:7.1} ms {:6.2} Gcyc  collisions {:>10} found {:>8} recall {:.4}", p.tables, p.hashes, p.votes, c.secs * 1e3, c.cycles / 1e9, coll, found, hit as f64 / truth.len() as f64);
            }
        }
        "kernels" => kernels(&std::fs::read(&a[2]).unwrap()),
        _ => panic!("mode"),
    }
}

/// `(i, j, value)` of every pair.
fn decode(records: &[Vec<u32>]) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    for r in records {
        let mut at = 0;
        while at < r.len() {
            let size = r[at + 1] as usize;
            out.extend(r[at + 2..at + 2 + size].chunks_exact(2).map(|pair| (r[at], pair[0], pair[1])));
            at += 2 + size;
        }
    }
    out
}

/// Best cycles per call over many repeats: the kernels with all data in L1 and branches learned.
fn best(name: &str, unit: &str, units: f64, mut f: impl FnMut()) {
    let mut low = f64::MAX; let mut ipc = 0.0;
    let m = mark(); f(); let one = m.cost().secs.max(1e-9);
    let calls = (2e-3 / one).ceil() as usize;
    for _ in 0..60 {
        let m = mark(); for _ in 0..calls { f() } let c = m.cost();
        let per = c.cycles / (calls as f64 * units);
        if per < low { low = per; ipc = c.instructions / c.cycles }
    }
    println!("{name:44} {low:8.3} cycles/{unit}  IPC {ipc:.2}");
}

fn kernels(data: &[u8]) {
    use std::hint::black_box as bb;
    let mut x = 1u64;
    let mut random = move || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 33) as usize };
    let mut set = Vec::new();
    search::set_bits(&data[..256], &mut set);
    set.retain(|&b| b < 1024); let mut low80 = [255; 80];
    let table: Vec<[u8; 80]> = (0..1024).map(|_| std::array::from_fn(|_| random() as u8)).collect();
    best("min over set bits, 80 lanes, table in L1", "bit-block", set.len() as f64, || { search::lowest(bb(&table), bb(&set), &mut low80); bb(&low80); });
    let mut out = Vec::with_capacity(4096);
    best("extract set bits", "bit", 200.0, || { out.clear(); search::set_bits(bb(&data[..256]), &mut out); bb(&out); });
    let partners: Vec<u32> = (0..256).map(|_| (random() % 20000) as u32).collect();
    let mut tally = vec![0u8; 20000]; let mut chosen = vec![0u32; 257]; let mut base = 0;
    best("vote, tally in L1", "collision", 256.0, || { base += 1; if base > 150 { base = 0; tally.fill(0) } bb(search::vote(bb(&partners), &mut tally, base, base + 2, &mut chosen, 0)); });
    let p = search::Params { bits: 2048, tables: 1, hashes: 4, votes: 2, near: 5, seed: 117649, threads: 1 };
    let small = search::keys(&data[..2048 * 256], &p);
    best("build buckets, 2,048 keys (with thread start)", "key", 2048.0, || { bb(search::index(bb(&small), &p)); });
    let words: Vec<u64> = vec![1; 64 << 20];
    for _ in 0..3 {
        let m = mark();
        par::jobs(512, 8, || (), |_, k| bb(words[k * (words.len() / 512)..(k + 1) * (words.len() / 512)].iter().fold(0u64, |a, b| a ^ b)));
        println!("memory read, 8 threads: {:.0} GB/s", words.len() as f64 * 8e-9 / m.cost().secs);
    }
    let (l, r) = (&data[..256], &data[256..512]);
    best("shared bits, safe Rust, in L1", "pair", 1.0, || { bb(search::count_ones(bb(l), bb(r), |a, b| a & b)); });
    best("shared bits of two fingerprints, in L1", "pair", 1.0, || { bb(exact::shared(bb(l), bb(r))); });
}
