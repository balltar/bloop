//! Compare compact Hermite forms against the bundled FLINT fixtures.

use rug::Integer;
use zzmat::{col_hnf, matrix::Matrix, rank_deficient::add_rows_to_row_hnf, row_hnf};

/// Decode a fixture field containing dimensions followed by signed row-major entries.
fn decode(field: &str) -> Matrix<Integer> {
    let mut words = field.split_whitespace();
    let rows = words.next().unwrap().parse().unwrap();
    let cols = words.next().unwrap().parse().unwrap();
    let entries = words.map(|word| word.parse::<Integer>().unwrap()).collect();
    Matrix::from_vec(rows, cols, entries)
}

/// Compare both orientations and direct row insertion with every bundled FLINT reference matrix.
#[test]
fn compact_hnf_matches_flint_corpus() {
    let corpus = include_str!("fixtures/hnf.txt");
    assert_eq!(corpus.lines().count(), 2151);
    for (index, line) in corpus.lines().enumerate() {
        let fields: Vec<_> = line.split(" | ").collect();
        assert_eq!(fields.len(), 3);
        let input = decode(fields[0]);
        let rows = decode(fields[1]);
        let cols = decode(fields[2]);
        let case = index + 1;
        assert_eq!(row_hnf(&input), rows, "row HNF, fixture line {case}");
        assert_eq!(col_hnf(&input), cols, "column HNF, fixture line {case}");
        assert_eq!(add_rows_to_row_hnf(&input, 0), rows, "insertion, fixture line {case}");
    }
}
