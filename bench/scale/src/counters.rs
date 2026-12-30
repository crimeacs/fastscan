//! Cycles and instructions of this process from macOS, without root. Other systems only give the time, and the
//! rest is not a number there.
use std::time::Instant;

#[cfg(target_os = "macos")]
#[repr(C)]
struct Usage { uuid: [u8; 16], words: [u64; 64] }
#[cfg(target_os = "macos")]
unsafe extern "C" { fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut Usage) -> i32; }

#[derive(Clone, Copy)]
pub struct Mark { at: Instant, instructions: f64, cycles: f64, pcycles: f64 }

#[derive(Clone, Copy, Debug, Default)]
pub struct Cost { pub secs: f64, pub instructions: f64, pub cycles: f64, pub pcycles: f64 }

#[cfg(not(target_os = "macos"))]
pub fn mark() -> Mark {
    Mark { at: Instant::now(), instructions: f64::NAN, cycles: f64::NAN, pcycles: f64::NAN }
}

#[cfg(target_os = "macos")]
pub fn mark() -> Mark {
    let mut u = Usage { uuid: [0; 16], words: [0; 64] };
    // SAFETY: the buffer is larger than rusage_info_v6 and correctly aligned.
    let rc = unsafe { proc_pid_rusage(std::process::id() as i32, 6, &mut u) };
    assert!(rc == 0);
    Mark { at: Instant::now(), instructions: u.words[INSTR] as f64, cycles: u.words[INSTR + 1] as f64, pcycles: u.words[PCYC] as f64 }
}
#[cfg(target_os = "macos")]
include!("offsets.rs");

impl Mark {
    pub fn cost(&self) -> Cost {
        let now = mark();
        Cost { secs: (now.at - self.at).as_secs_f64(), instructions: now.instructions - self.instructions,
               cycles: now.cycles - self.cycles, pcycles: now.pcycles - self.pcycles }
    }
}
