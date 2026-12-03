//! Read a matrix and FLINT reference from stdin. Time only the requested HNF.
use rug::Integer;
use std::io::{self, Read};
use std::time::Instant;
use zzmat::{matrix::Matrix, pernet_stein::row_hnf_pernet_stein, row_hnf};

/// Decode row count, column count and row-major integers from the worker input stream.
fn read_matrix(words: &mut std::str::SplitWhitespace<'_>) -> Matrix<Integer> {
    let m: usize = words.next().unwrap().parse().unwrap();
    let n: usize = words.next().unwrap().parse().unwrap();
    let entries = (0..m * n)
        .map(|_| words.next().unwrap().parse().unwrap())
        .collect();
    Matrix::from_vec(m, n, entries)
}

/// Read a matrix and its FLINT reference, time the selected driver and validate every result.
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let method = &args[1];
    let repeats: usize = args[2].parse().unwrap();
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).unwrap();
    let mut words = text.split_whitespace();
    let a = read_matrix(&mut words);
    let expected = read_matrix(&mut words);
    let mut rng = rug::rand::RandState::new();
    let seed = args.get(3).map_or(101, |s| s.parse::<u64>().unwrap());
    rng.seed(&Integer::from(seed));
    let batch = args.get(4).map_or(4, |s| s.parse().unwrap());
    let budget = if args.get(4).is_some() { 12 } else { 4 };
    for iteration in 0..=repeats {
        #[cfg(feature = "bench-profile")]
        zzmat::bench_profile::take_detail();
        let mut trial = None;
        let start = Instant::now();
        let h = match method.as_str() {
            "general" => Some(row_hnf(&a)),
            "insertion" => Some(zzmat::rank_deficient::add_rows_to_row_hnf(&a, 0)),
            "ps" => row_hnf_pernet_stein(&a),
            "projection" => {
                let result =
                    zzmat::projection_hnf::row_hnf_projection_batched(&a, &mut rng, budget, batch)
                        .unwrap();
                trial = Some((result.probes_used, result.used_fallback));
                Some(result.h)
            }
            _ => panic!("unknown HNF driver"),
        };
        let ns = start.elapsed().as_nanos();
        let h = h.expect("HNF driver exhausted its prime list");
        assert_eq!(h, expected, "FLINT comparison failed");
        if iteration > 0 {
            print!("{ns}");
            #[cfg(feature = "bench-profile")]
            for elapsed in zzmat::bench_profile::take_detail() {
                print!(",{elapsed}");
            }
            if let Some((probes, fallback)) = trial {
                print!(",{probes},{fallback}");
            }
            println!();
        }
    }
}
