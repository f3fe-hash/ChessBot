use chess::{Board, ChessMove, MoveGen};
use std::collections::HashMap;
use std::sync::OnceLock;

const OPENING_LINES: &[&[&str]] = &[
    &[
        "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
    ],
    &[
        "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5",
    ],
    &[
        "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3",
    ],
    &["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"],
    &["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4"],
    &["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],
    &["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"],
    &[
        "d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6",
    ],
    &["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6"],
    &["g1f3", "d7d5", "d2d4", "g8f6", "c2c4", "e7e6"],
    &["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4"],
    &["e2e4", "e7e5", "g1f3", "b8c6", "b1c3", "g8f6"],
    &[
        "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6", "e1g1",
    ],
    &[
        "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6", "d2d4", "e5d4", "c3d4",
        "c5b4",
    ],
    &["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f1c4"],
    &["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4"],
    &[
        "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6",
    ],
    &[
        "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6",
    ],
    &[
        "e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "a7a6", "b1c3",
    ],
    &[
        "e2e4", "c7c5", "c2c3", "g8f6", "e4e5", "f6d5", "d2d4", "c5d4", "c3d4",
    ],
    &[
        "e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5", "c2c3", "b8c6", "g1f3",
    ],
    &[
        "e2e4", "e7e6", "d2d4", "d7d5", "e4d5", "e6d5", "b1c3", "g8f6",
    ],
    &["e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5"],
    &[
        "e2e4", "c7c6", "d2d4", "d7d5", "e4d5", "c6d5", "c2c4", "g8f6", "b1c3",
    ],
    &[
        "e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5", "d2d4", "g8f6", "g1f3",
    ],
    &["e2e4", "d7d5", "e4d5", "g8f6", "d2d4", "f6d5"],
    &[
        "e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6", "g1f3", "g7g6",
    ],
    &[
        "e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6", "g1f3", "f8g7",
    ],
    &[
        "d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6", "e2e3", "e7e6", "f1c4", "c7c5",
    ],
    &[
        "d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "d5c4", "a2a4",
    ],
    &[
        "d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "e7e6", "e2e3",
    ],
    &[
        "d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5",
    ],
    &[
        "d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e8g8",
    ],
    &[
        "d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5", "e2e4", "d5c3",
    ],
    &[
        "d2d4", "f7f5", "g2g3", "g8f6", "f1g2", "e7e6", "g1f3", "f8e7", "e1g1",
    ],
    &[
        "c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5", "c4d5", "f6d5",
    ],
    &[
        "c2c4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6", "f1g2", "f8g7",
    ],
    &[
        "g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "e7e6", "e1g1", "f8e7", "c2c4",
    ],
    &[
        "d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "e7e6", "g1f3", "f8d6", "c2c3", "e8g8",
    ],
];

pub(super) fn opening_book() -> &'static HashMap<u64, Vec<ChessMove>> {
    static BOOK: OnceLock<HashMap<u64, Vec<ChessMove>>> = OnceLock::new();

    BOOK.get_or_init(|| {
        let mut book = HashMap::<u64, Vec<ChessMove>>::new();
        for line in OPENING_LINES {
            let mut board = Board::default();
            for text in *line {
                let chess_move: ChessMove = text
                    .parse()
                    .expect("opening-book moves must use valid UCI notation");
                assert!(
                    MoveGen::new_legal(&board).any(|legal_move| legal_move == chess_move),
                    "opening-book line contains an illegal move: {text}"
                );
                book.entry(board.get_hash()).or_default().push(chess_move);
                board = board.make_move_new(chess_move);
            }
        }

        for moves in book.values_mut() {
            let mut unique_moves = Vec::new();
            for chess_move in moves.drain(..) {
                if !unique_moves.contains(&chess_move) {
                    unique_moves.push(chess_move);
                }
            }
            *moves = unique_moves;
        }
        book
    })
}
