pub mod bot;

use bot::create_chess_bot;
use chess::{Board, BoardStatus, ChessMove, Color, MoveGen};
use std::io::{self, BufRead, Write};
use std::str::FromStr;

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    let mut board = Board::default();
    let mut bot = create_chess_bot();

    for line in stdin.lock().lines() {
        let line = line?;
        let mut words = line.split_whitespace();
        let Some(command) = words.next() else {
            continue;
        };
        let arguments: Vec<&str> = words.collect();

        match command {
            "uci" => {
                writeln!(stdout, "id name ChessBot")?;
                writeln!(stdout, "id author f3fe-hash")?;
                writeln!(stdout, "uciok")?;
            }
            "isready" => writeln!(stdout, "readyok")?,
            "ucinewgame" => {
                board = Board::default();
                bot = create_chess_bot();
            }
            "position" => match parse_position(&arguments) {
                Ok(position) => board = position,
                Err(message) => writeln!(stdout, "info string Invalid position: {message}")?,
            },
            "go" => match parse_go_limits(&arguments) {
                Ok(limits) => {
                    if board.status() == BoardStatus::Ongoing {
                        let best_move = if let Some(depth) = limits.depth {
                            bot.search_best_move(board, depth)
                        } else {
                            bot.search_moves(board, limits.time_limit_ms(board))
                        };
                        writeln!(stdout, "bestmove {best_move}")?;
                    } else {
                        writeln!(stdout, "bestmove 0000")?;
                    }
                }
                Err(message) => writeln!(stdout, "info string Invalid go command: {message}")?,
            },
            "quit" => break,
            "stop" | "ponderhit" | "debug" | "setoption" | "register" => {}
            _ => {}
        }

        stdout.flush()?;
    }

    Ok(())
}

fn parse_position(arguments: &[&str]) -> Result<Board, String> {
    let (mut board, moves_start) = match arguments.first().copied() {
        Some("startpos") => (Board::default(), 1),
        Some("fen") if arguments.len() >= 7 => {
            let fen = arguments[1..7].join(" ");
            let board = Board::from_str(&fen).map_err(|error| error.to_string())?;
            (board, 7)
        }
        Some("fen") => return Err("FEN must contain six fields".to_owned()),
        _ => return Err("expected 'startpos' or 'fen'".to_owned()),
    };

    if moves_start == arguments.len() {
        return Ok(board);
    }
    if arguments[moves_start] != "moves" {
        return Err("expected 'moves' after the position".to_owned());
    }

    for text in &arguments[moves_start + 1..] {
        let chess_move =
            ChessMove::from_str(text).map_err(|_| format!("invalid UCI move '{text}'"))?;
        if !MoveGen::new_legal(&board).any(|legal_move| legal_move == chess_move) {
            return Err(format!("illegal move '{text}'"));
        }
        board = apply_move(board, chess_move);
    }

    Ok(board)
}

#[derive(Debug, Default, PartialEq, Eq)]
struct GoLimits {
    depth: Option<u8>,
    move_time_ms: Option<u64>,
    white_time_ms: Option<u64>,
    black_time_ms: Option<u64>,
    white_increment_ms: u64,
    black_increment_ms: u64,
    moves_to_go: Option<u64>,
}

impl GoLimits {
    fn time_limit_ms(&self, board: Board) -> u32 {
        if let Some(move_time_ms) = self.move_time_ms {
            return move_time_ms.min(u32::MAX as u64) as u32;
        }

        let (remaining, increment) = match board.side_to_move() {
            Color::White => (self.white_time_ms, self.white_increment_ms),
            Color::Black => (self.black_time_ms, self.black_increment_ms),
        };
        let Some(remaining) = remaining else {
            return 1_000;
        };

        let moves_to_go = self.moves_to_go.unwrap_or(30).max(1);
        let allocation = (remaining / moves_to_go).saturating_add(increment.saturating_mul(3) / 4);
        allocation.min(remaining).min(u32::MAX as u64) as u32
    }
}

fn parse_go_limits(arguments: &[&str]) -> Result<GoLimits, String> {
    let mut limits = GoLimits::default();
    let mut index = 0;

    while index < arguments.len() {
        let key = arguments[index];
        index += 1;
        if matches!(key, "ponder" | "infinite") {
            continue;
        }

        let Some(value) = arguments.get(index) else {
            return Err(format!("missing value for '{key}'"));
        };
        index += 1;
        let parse_value = || {
            value
                .parse::<u64>()
                .map_err(|_| format!("invalid number for '{key}': '{value}'"))
        };

        match key {
            "depth" => {
                let depth = parse_value()?;
                limits.depth =
                    Some(u8::try_from(depth).map_err(|_| "depth must be between 0 and 255")?);
            }
            "movetime" => limits.move_time_ms = Some(parse_value()?),
            "wtime" => limits.white_time_ms = Some(parse_value()?),
            "btime" => limits.black_time_ms = Some(parse_value()?),
            "winc" => limits.white_increment_ms = parse_value()?,
            "binc" => limits.black_increment_ms = parse_value()?,
            "movestogo" => limits.moves_to_go = Some(parse_value()?),
            _ => {}
        }
    }

    Ok(limits)
}

fn apply_move(board: Board, chess_move: ChessMove) -> Board {
    let mut next_board = Board::default();
    board.make_move(chess_move, &mut next_board);
    next_board
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_starting_position_and_uci_moves() {
        let board = parse_position(&["startpos", "moves", "e2e4", "e7e5"]).unwrap();

        assert_eq!(board.side_to_move(), Color::White);
        assert!(board.piece_on("e5".parse().unwrap()).is_some());
        assert!(board.piece_on("e4".parse().unwrap()).is_some());
    }

    #[test]
    fn rejects_illegal_position_moves() {
        assert!(parse_position(&["startpos", "moves", "e2e5"]).is_err());
    }

    #[test]
    fn parses_async_lio_time_control_and_allocates_for_side_to_move() {
        let limits = parse_go_limits(&[
            "wtime", "60000", "btime", "30000", "winc", "1000", "binc", "500",
        ])
        .unwrap();

        assert_eq!(limits.time_limit_ms(Board::default()), 2_750);
        let black_to_move: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
            .parse()
            .unwrap();
        assert_eq!(limits.time_limit_ms(black_to_move), 1_375);
    }

    #[test]
    fn explicit_move_time_takes_precedence_and_is_bounded() {
        let limits = parse_go_limits(&["movetime", "500"]).unwrap();
        assert_eq!(limits.time_limit_ms(Board::default()), 500);
    }
}
