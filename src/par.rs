//! Splits work over threads. Every worker owns a disjoint slice, so no `unsafe` is needed.

/// The number of threads to use where the caller asked for `wanted`, of which 0 means all cores.
pub fn threads(wanted: usize) -> usize {
    if wanted > 0 { wanted } else { std::thread::available_parallelism().map_or(8, |count| count.get()) }
}

/// Calls `work(first_row, rows)` on contiguous groups of `width`-element rows of `data`.
pub fn rows<T: Send, F>(data: &mut [T], width: usize, threads: usize, work: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let count = data.len() / width;
    if count == 0 {
        return;
    }
    let share = count.div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        for (part, chunk) in data.chunks_mut(share * width).enumerate() {
            let work = &work;
            scope.spawn(move || work(part * share, chunk));
        }
    });
}

/// Runs `work(j)` for each `j < count` on whichever thread is free, and returns results in order.
pub fn jobs<T: Send, S, I, F>(count: usize, threads: usize, init: I, work: F) -> Vec<T>
where
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> T + Sync,
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let mut tagged: Vec<(usize, T)> = Vec::with_capacity(count);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..threads.max(1).min(count.max(1)) {
            let (next, init, work) = (&next, &init, &work);
            handles.push(scope.spawn(move || {
                let mut state = init();
                let mut done = Vec::new();
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= count {
                        return done;
                    }
                    done.push((j, work(&mut state, j)));
                }
            }));
        }
        for handle in handles {
            tagged.extend(handle.join().unwrap());
        }
    });
    tagged.sort_unstable_by_key(|entry| entry.0);
    tagged.into_iter().map(|entry| entry.1).collect()
}
