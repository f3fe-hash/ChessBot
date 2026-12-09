pub mod bot;

use bot::{ChessBot, create_chess_bot};
use chess::{Board, BoardStatus, ChessMove, Color, File, MoveGen, Piece, Rank, Square};
use std::io::{self, Write};
use std::str::FromStr;

fn main() {
    let mut board = Board::default();
    let mut bot: ChessBot = create_chess_bot();
    let mut timelimit_ms = 1_000u32;

    println!("ChessBot CLI. Type 'help' to see available commands.");

    loop {
        print!("> ");
        if let Err(error) = io::stdout().flush() {
            eprintln!("Failed to write prompt: {error}");
            break;
        }

        let mut line = String::new();
        match io::stdin().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(error) => {
                eprintln!("Failed to read command: {error}");
                break;
            }
        }

        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let mut parts = line.splitn(2, char::is_whitespace);
        let command = parts.next().unwrap_or_default();
        let argument = parts.next().unwrap_or_default().trim();

        match command {
            "help" => print_help(),
            "quit" => break,
            "timelimit" => match parse_timelimit(argument) {
                Ok(milliseconds) => {
                    timelimit_ms = milliseconds;
                    println!("Timelimit set to {argument} seconds.");
                }
                Err(message) => println!("{message}"),
            },
            "eval" => match parse_depth(argument) {
                Ok(depth) => {
                    let score_cp = bot.search(board, depth);
                    let score_p: f32 = (score_cp as f32) / 100.0;
                    println!(
                        "Evaluation at depth {depth}: {score_cp}cp or {score_p}p (positive favors White, negative favors Black)."
                    );
                }
                Err(message) => println!("{message}"),
            },
            "bot" => {
                if !argument.is_empty() {
                    println!("Usage: bot");
                    continue;
                }
                play_bot_turn(&mut board, &mut bot, timelimit_ms);
            }
            "move" => {
                if argument.is_empty() {
                    println!("Usage: move <uci-move> (for example: move e2e4)");
                    continue;
                }

                let player_move = match ChessMove::from_str(argument) {
                    Ok(chess_move) => chess_move,
                    Err(_) => {
                        println!("Invalid move format: {argument}");
                        continue;
                    }
                };
                if !MoveGen::new_legal(&board).any(|legal_move| legal_move == player_move) {
                    println!("Illegal move: {player_move}");
                    continue;
                }

                board = apply_move(board, player_move);
                println!("You played {player_move}.");
                play_bot_turn(&mut board, &mut bot, timelimit_ms);
            }
            "load-fen" => {
                if argument.is_empty() {
                    println!("Usage: load-fen <fen>");
                    continue;
                }

                match Board::from_str(argument) {
                    Ok(loaded_board) => {
                        board = loaded_board;
                        println!("Position loaded.");
                        println!("{}", render_board(&board));
                    }
                    Err(error) => println!("Invalid FEN: {error}"),
                }
            }
            "board" => {
                if !argument.is_empty() {
                    println!("Usage: board");
                    continue;
                }
                println!("{}", render_board(&board));
            }
            "expost-fen" | "export-fen" => {
                if !argument.is_empty() {
                    println!("Usage: expost-fen");
                    continue;
                }
                println!("{}", board);
            }
            "reset" => {
                if !argument.is_empty() {
                    println!("Usage: reset");
                    continue;
                }
                board = Board::default();
                println!("Board reset.");
                println!("{}", render_board(&board));
            }
            _ => println!("Unknown command: {command}. Type 'help' to see available commands."),
        }
    }

    println!("Goodbye.");
}

fn apply_move(board: Board, chess_move: ChessMove) -> Board {
    let mut next_board = Board::default();
    board.make_move(chess_move, &mut next_board);
    next_board
}

fn play_bot_turn(board: &mut Board, bot: &mut ChessBot, timelimit_ms: u32) {
    if board.status() != BoardStatus::Ongoing {
        println!("Game over: {:?}.", board.status());
        return;
    }

    let bot_move = bot.search_moves(*board, timelimit_ms);
    if !MoveGen::new_legal(board).any(|legal_move| legal_move == bot_move) {
        println!("Bot did not return a legal move.");
        return;
    }

    *board = apply_move(*board, bot_move);
    println!("Bot played {bot_move}.");
    let stats = bot.last_search_stats();
    println!(
        "Search: depth {} completed, {} nodes searched.",
        stats.completed_depth, stats.nodes_searched
    );
    println!("{}", render_board(board));
}

fn render_board(board: &Board) -> String {
    let mut output = String::from("  +---+---+---+---+---+---+---+---+");

    for rank in (0..8).rev() {
        output.push_str(&format!("\n{} |", rank + 1));
        for file in 0..8 {
            let square = Square::make_square(Rank::from_index(rank), File::from_index(file));
            let symbol = match (board.piece_on(square), board.color_on(square)) {
                (Some(piece), Some(color)) => piece_symbol(piece, color),
                _ => '.',
            };
            output.push_str(&format!(" {symbol} |"));
        }
        output.push_str("\n  +---+---+---+---+---+---+---+---+");
    }

    output.push_str("\n    a   b   c   d   e   f   g   h\n");

    let turn: &str = if board.side_to_move() == Color::White {"White"} else {"Black"};
    output.push_str(&format!("It is {}'s turn.", turn));
    output
}

fn piece_symbol(piece: Piece, color: Color) -> char {
    let symbol = match piece {
        Piece::Pawn => 'p',
        Piece::Knight => 'n',
        Piece::Bishop => 'b',
        Piece::Rook => 'r',
        Piece::Queen => 'q',
        Piece::King => 'k',
    };

    match color {
        Color::White => symbol.to_ascii_uppercase(),
        Color::Black => symbol,
    }
}

fn parse_timelimit(argument: &str) -> Result<u32, &'static str> {
    let seconds = argument
        .parse::<f64>()
        .map_err(|_| "Usage: timelimit <seconds> (for example: timelimit 1.5)")?;
    if !seconds.is_finite() || seconds < 0.0 {
        return Err("Timelimit must be a finite, non-negative number of seconds.");
    }

    let milliseconds = (seconds * 1_000.0).ceil();
    if milliseconds > u32::MAX as f64 {
        return Err("Timelimit is too large (maximum is about 49 days).");
    }

    Ok(milliseconds as u32)
}

fn parse_depth(argument: &str) -> Result<u8, &'static str> {
    argument
        .parse::<u8>()
        .map_err(|_| "Usage: eval <depth> (depth must be an integer from 0 to 255)")
}

fn print_help() {
    println!("Commands:");
    println!("  move <uci-move>   Play a move, for example: move e2e4");
    println!("  bot               Make the bot play the side to move");
    println!("  timelimit <secs>  Set the bot's search time in seconds");
    println!("  eval <depth>      Evaluate the current position at the given depth");
    println!("  load-fen <fen>    Load a position from FEN");
    println!("  board             Print the current board");
    println!("  expost-fen        Print the current position as FEN");
    println!("  reset             Reset to the starting position");
    println!("  quit              Exit the CLI");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_decimal_timelimits_as_milliseconds() {
        assert_eq!(parse_timelimit("1.25"), Ok(1_250));
        assert_eq!(parse_timelimit("0.0001"), Ok(1));
    }

    #[test]
    fn rejects_invalid_timelimits() {
        assert!(parse_timelimit("-1").is_err());
        assert!(parse_timelimit("NaN").is_err());
        assert!(parse_timelimit("not-a-number").is_err());
    }

    #[test]
    fn parses_evaluation_depth() {
        assert_eq!(parse_depth("0"), Ok(0));
        assert_eq!(parse_depth("8"), Ok(8));
        assert!(parse_depth("-1").is_err());
        assert!(parse_depth("256").is_err());
        assert!(parse_depth("1.5").is_err());
    }

    #[test]
    fn renders_starting_board_with_coordinates_and_piece_case() {
        let rendered = render_board(&Board::default());

        assert!(rendered.contains("8 | r | n | b | q | k | b | n | r |"));
        assert!(rendered.contains("1 | R | N | B | Q | K | B | N | R |"));
        assert!(rendered.contains("    a   b   c   d   e   f   g   h"));
        assert!(rendered.contains("+---+---+---+---+---+---+---+---+"));
    }
}
