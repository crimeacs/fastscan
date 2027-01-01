//! Collapse only verified identical nonempty rows. A missed duplicate stays searchable.
use super::{Row, par};

const END: u32 = u32::MAX;

pub struct Groups {
    next: Vec<u32>,
}

impl Groups {
    pub fn collect(
        ids: &[u32],
        split: &[usize],
        rows: &[Row],
        meta: &[(usize, u128)],
        sizes: &mut [usize],
    ) -> Self {
        let workers = split.len() - 1;
        let groups = par::jobs(
            workers,
            workers,
            || (),
            |_, worker| {
                let chunk = &ids[split[worker]..split[worker + 1]];
                let slots = chunk.len().next_power_of_two();
                let mut seen = vec![(0u32, END); slots];
                let mut matches = Vec::new();
                for &id in chunk {
                    let (size, fold) = meta[id as usize];
                    if size == 0 {
                        continue;
                    }
                    // A collision replaces the cached representative, never the row itself.
                    let key = (fold as u64 ^ (fold >> 64) as u64).wrapping_mul(0x9e3779b97f4a7c15);
                    let slot = &mut seen[(key >> 32) as usize & (slots - 1)];
                    let (tag, first) = *slot;
                    if tag == key as u32
                        && first != END
                        && rows[first as usize] == rows[id as usize]
                    {
                        matches.push((id, first));
                    } else {
                        *slot = (key as u32, id);
                    }
                }
                matches
            },
        );
        let mut next = vec![END; rows.len()];
        for (id, first) in groups.into_iter().flatten() {
            next[id as usize] = next[first as usize];
            next[first as usize] = id;
            sizes[id as usize] = 0; // Skip emission only after choosing the sketch and order.
        }
        Self { next }
    }

    pub fn members(&self, first: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(first), |&id| {
            let other = self.next[id];
            (other != END).then_some(other as usize)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_fold_is_insufficient() {
        let rows = [[0; 256], [1; 256], [2; 256], [1; 256], [1; 256]];
        let mut sizes = [0, 256, 256, 256, 256];
        let split = [0, rows.len()];
        let meta = sizes.map(|size| (size, 42));
        let groups = Groups::collect(&[0, 1, 2, 3, 4], &split, &rows, &meta, &mut sizes);
        assert_eq!(sizes, [0, 256, 256, 256, 0]);
        assert_eq!(groups.members(1).collect::<Vec<_>>(), [1]);
        assert_eq!(groups.members(3).collect::<Vec<_>>(), [3, 4]);
    }
}
