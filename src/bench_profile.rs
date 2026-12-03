//! Optional, single-thread per-run wall-clock counters for the HNF benchmark.
use std::cell::RefCell;
use std::time::Instant;

#[derive(Clone, Copy)]
/// Timed stages of a benchmark call; the final three subdivide the square-kernel counter.
pub enum Stage {
    /// Modular rank-profile discovery.
    Profile,
    /// Determinant computation or reusable factorization.
    Determinants,
    /// Inclusive square HNF kernel.
    Square,
    /// Right-hand-side solving and reconstruction.
    Solve,
    /// Kernel-vector construction.
    Kernel,
    /// Insertion of additional lattice generators.
    Insertion,
    /// Bézout coefficients for the square update.
    Bezout,
    /// Two-row arithmetic inside the square kernel.
    RowPair,
    /// Centered residue reduction inside the square kernel.
    Center,
}


thread_local! {
    static TIMES: RefCell<[u128; 9]> = const { RefCell::new([0; 9]) };
}

/// Labels for the six top-level counters in output order.
pub const NAMES: [&str; 6] = ["profile", "determinants", "square", "solve", "kernel", "insertion"];

/// Read and reset this thread's counters, returning the six top-level durations in nanoseconds.
pub fn take() -> [u128; 6] {
    take_detail()[..6].try_into().unwrap()
}

/// The last three counters subdivide the square stage and are included in it.
pub fn take_detail() -> [u128; 9] {
    TIMES.with(|times| times.replace([0; 9]))
}

pub(crate) struct Timer(Stage, Instant);
impl Timer {
    /// Start a scope timer charged to the selected stage when the timer is dropped.
    pub(crate) fn start(stage: Stage) -> Self { Self(stage, Instant::now()) }
}
impl Drop for Timer {
    /// Accumulate elapsed nanoseconds for this stage in the calling thread.
    fn drop(&mut self) {
        let elapsed = self.1.elapsed().as_nanos();
        TIMES.with(|times| times.borrow_mut()[self.0 as usize] += elapsed);
    }
}

/// Exact reset semantics independent of clock resolution.
#[cfg(test)]
mod tests {
    use super::*;

    /// Both views consume the counters, and the short view returns top-level stages in order.
    #[test]
    fn reading_resets_all_stages() {
        TIMES.with(|t| t.replace([1,2,3,4,5,6,7,8,9]));
        assert_eq!(take(),[1,2,3,4,5,6]);
        assert_eq!(take_detail(),[0;9]);
        TIMES.with(|t| t.replace([9;9]));
        assert_eq!(take_detail(),[9;9]);
        assert_eq!(take(),[0;6]);
    }
}
