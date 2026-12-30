//! Where the pieces of a long recording start.
//!
//! Two copies of a signal rarely start at the same fraction of a step. With a piece every `step`
//! frames their pieces can be half a step apart, and then look different. Here the gaps are uneven
//! instead: for any shift between two copies, some piece of one starts at the frame of a piece of
//! the other. The marks are difference sets: every difference, modulo the length of the pattern, is
//! that of two marks.

/// Marks in one round of the pattern, and its length.
const PATTERNS: [(&[usize], usize); 3] = [(&[0, 1, 3, 9], 13), (&[0, 1, 4, 14, 16], 21), (&[0, 1, 3, 8, 12, 18], 31)];

/// The frames at which pieces start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Starts {
    marks: &'static [usize],
    length: usize,
    /// Frames per unit of the pattern. Copies meet up to half of this.
    unit: usize,
}

impl Starts {
    /// A piece every `step` frames.
    pub fn even(step: usize) -> Self {
        Self { marks: &[0], length: 1, unit: step.max(1) }
    }

    /// About as many pieces as every `step` frames, but at uneven gaps. Steps of 1 and 2 stay even,
    /// because copies are then at most one frame apart.
    pub fn uneven(step: usize) -> Self {
        if step <= 2 {
            return Self::even(step);
        }
        // The finest unit that has nearly the wanted number of pieces.
        for unit in 1.. {
            let gap = |&(marks, length): &(&[usize], usize)| (unit * length) as f64 / marks.len() as f64 / step as f64;
            let off = |pattern: &(&[usize], usize)| gap(pattern).ln().abs();
            let best = PATTERNS.iter().min_by(|a, b| off(a).total_cmp(&off(b))).unwrap();
            if off(best) < 0.1 {
                return Self { marks: best.0, length: best.1, unit };
            }
        }
        unreachable!()
    }

    /// The first frame of a piece.
    #[inline(always)]
    pub fn at(&self, piece: usize) -> usize {
        (piece / self.marks.len() * self.length + self.marks[piece % self.marks.len()]) * self.unit
    }

    /// The number of pieces that start before `frame`.
    pub fn before(&self, frame: usize) -> usize {
        let units = frame.div_ceil(self.unit);
        units / self.length * self.marks.len() + self.marks.iter().filter(|&&mark| mark < units % self.length).count()
    }

    /// The number of pieces of `length` frames in a recording of `frames`.
    pub fn count(&self, frames: usize, length: usize) -> usize {
        if frames < length { 0 } else { self.before(frames - length + 1) }
    }

    /// The largest number such that pieces at least `frames` frames apart are always at least so many
    /// numbers apart. Some pieces so many numbers apart are closer in time.
    pub fn numbers(&self, frames: usize) -> usize {
        (0..self.marks.len()).map(|piece| self.before(self.at(piece) + frames) - piece).min().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_meet_at_any_shift() {
        for (marks, length) in PATTERNS {
            for shift in 0..length {
                assert!(marks.iter().any(|a| marks.iter().any(|b| (a + shift) % length == *b)), "{length}: {shift}");
            }
        }
    }

    #[test]
    fn counts_and_gaps_agree_with_the_starts() {
        for step in 1..200 {
            for starts in [Starts::even(step), Starts::uneven(step)] {
                let all: Vec<usize> = (0..400).map(|piece| starts.at(piece)).collect();
                assert!(all.windows(2).all(|pair| pair[0] < pair[1]));
                let gap = all[360] as f64 / 360.0 / step as f64;
                assert!((0.9..1.11).contains(&gap), "{step}: {gap}");
                for frame in (0..all[300]).step_by(1 + step / 7) {
                    assert_eq!(starts.before(frame), all.iter().filter(|&&at| at < frame).count());
                }
                for frames in [1, 7, 32, 100, 10 * step] {
                    let numbers = starts.numbers(frames);
                    let least = (0..50).map(|i| (i..400).find(|&j| all[j] >= all[i] + frames).map_or(400, |j| j - i)).min().unwrap();
                    assert_eq!(numbers, least.min(400), "{step} {frames}");
                }
            }
        }
        assert_eq!((Starts::uneven(5).at(7), Starts::uneven(10).at(7), Starts::uneven(5).count(31, 32)), (32, 64, 0));
    }
}
