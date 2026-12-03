//! Time a whole Smith call and verify its result after the timer stops.
use rug::Integer;
use std::{
    io::{self, Read},
    time::Instant,
};
use zzmat::{matrix::Matrix, smith_decomposition, smith_invariants, solve::det_bareiss};

/// Read dimensions, coefficients and expected factors, then print measured nanoseconds.
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let repeats: usize = args[2].parse().unwrap();
    let mut data = String::new();
    io::stdin().read_to_string(&mut data).unwrap();
    let mut it = data.split_whitespace();
    let m: usize = it.next().unwrap().parse().unwrap();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut values = it.map(|x| x.parse::<Integer>().unwrap());
    let a = Matrix::from_vec(m, n, values.by_ref().take(m * n).collect());
    let factors: Vec<_> = values.collect();
    let mut expected = Matrix::zero(m, n);
    for (i, d) in factors.iter().enumerate() {
        expected[(i, i)] = d.clone();
    }
    for run in 0..=repeats {
        let start = Instant::now();
        let ns = match args[1].as_str() {
            "factors" => {
                let d = smith_invariants(&a);
                let ns = start.elapsed().as_nanos();
                assert_eq!(d, factors);
                ns
            }
            "witness" => {
                let s = smith_decomposition(&a);
                let ns = start.elapsed().as_nanos();
                assert_eq!(s.d, expected);
                assert_eq!(s.u.mul(&a).mul(&s.v), expected);
                assert_eq!(det_bareiss(&s.u).abs(), 1);
                assert_eq!(det_bareiss(&s.v).abs(), 1);
                ns
            }
            _ => panic!("choose factors or witness"),
        };
        if run > 0 {
            println!("{ns}");
        }
    }
}
