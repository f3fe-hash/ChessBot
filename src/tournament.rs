use chess::{BoardStatus, ChessMove, Color, Game, MoveGen};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::str::FromStr;

const BASE_VERSION: &str = "v1.4";
const OPPONENT_VERSION: &str = "v1.3";
const GAMES: usize = 20;
const MOVE_TIME_MS: u32 = 100;
const MAX_PLIES: usize = 300;

fn main() -> io::Result<()> {
    let versions_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("versions");
    let base_path = version_path(&versions_dir, BASE_VERSION)?;
    let opponent_path = version_path(&versions_dir, OPPONENT_VERSION)?;
    let mut score = Score::default();

    println!(
        "Tournament: {BASE_VERSION} vs {OPPONENT_VERSION} ({GAMES} games, {MOVE_TIME_MS} ms/move)"
    );

    for game_number in 0..GAMES {
        let base_color = if game_number % 2 == 0 {
            Color::White
        } else {
            Color::Black
        };
        let result = play_game(&base_path, &opponent_path, base_color)?;
        score.record(result, base_color);
        println!(
            "Game {}: {}",
            game_number + 1,
            result.description(BASE_VERSION, OPPONENT_VERSION, base_color)
        );
    }

    println!(
        "Final ({BASE_VERSION}): {} wins, {} draws, {} losses ({:.1}% / {:.1}% / {:.1}%)",
        score.wins,
        score.draws,
        score.losses,
        score.percentage(score.wins),
        score.percentage(score.draws),
        score.percentage(score.losses),
    );

    Ok(())
}

fn version_path(versions_dir: &Path, version: &str) -> io::Result<PathBuf> {
    if Path::new(version).components().count() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Version name must be a filename: {version}"),
        ));
    }

    let path = versions_dir.join(version);
    if !path.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Engine binary not found: {}", path.display()),
        ));
    }

    Ok(path)
}

fn play_game(base_path: &Path, opponent_path: &Path, base_color: Color) -> io::Result<ResultKind> {
    let mut base = UciEngine::start(base_path)?;
    let mut opponent = UciEngine::start(opponent_path)?;
    base.new_game()?;
    opponent.new_game()?;

    let mut game = Game::new();
    let mut moves = Vec::new();

    for _ in 0..MAX_PLIES {
        let board = game.current_position();
        if board.status() == BoardStatus::Checkmate {
            return Ok(ResultKind::Win(!board.side_to_move()));
        }
        if board.status() == BoardStatus::Stalemate || game.can_declare_draw() {
            return Ok(ResultKind::Draw);
        }

        let engine = if board.side_to_move() == base_color {
            &mut base
        } else {
            &mut opponent
        };
        let chess_move = engine.best_move(&moves)?;
        if !MoveGen::new_legal(&board).any(|legal_move| legal_move == chess_move) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} returned illegal move {chess_move}", engine.name),
            ));
        }

        game.make_move(chess_move);
        moves.push(chess_move);
    }

    Ok(ResultKind::Draw)
}

struct UciEngine {
    name: String,
    child: Child,
    input: BufWriter<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl UciEngine {
    fn start(path: &Path) -> io::Result<Self> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("Failed to start {}: {error}", path.display()),
                )
            })?;
        let input = child.stdin.take().ok_or_else(|| {
            io::Error::other(format!("Failed to open stdin for {}", path.display()))
        })?;
        let output = child.stdout.take().ok_or_else(|| {
            io::Error::other(format!("Failed to open stdout for {}", path.display()))
        })?;
        let mut engine = Self {
            name: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            child,
            input: BufWriter::new(input),
            output: BufReader::new(output),
        };

        engine.send("uci")?;
        engine.read_until("uciok")?;
        engine.ready()?;
        Ok(engine)
    }

    fn new_game(&mut self) -> io::Result<()> {
        self.send("ucinewgame")?;
        self.ready()
    }

    fn ready(&mut self) -> io::Result<()> {
        self.send("isready")?;
        self.read_until("readyok")
    }

    fn best_move(&mut self, moves: &[ChessMove]) -> io::Result<ChessMove> {
        let mut position = String::from("position startpos");
        if !moves.is_empty() {
            position.push_str(" moves");
            for chess_move in moves {
                position.push(' ');
                position.push_str(&chess_move.to_string());
            }
        }
        self.send(&position)?;
        self.send(&format!("go movetime {MOVE_TIME_MS}"))?;

        loop {
            let line = self.read_line()?;
            if let Some(move_text) = line.strip_prefix("bestmove ") {
                let move_text = move_text.split_whitespace().next().unwrap_or_default();
                return ChessMove::from_str(move_text).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{} returned invalid bestmove: {line}", self.name),
                    )
                });
            }
        }
    }

    fn send(&mut self, command: &str) -> io::Result<()> {
        writeln!(self.input, "{command}")?;
        self.input.flush()
    }

    fn read_until(&mut self, expected: &str) -> io::Result<()> {
        loop {
            let line = self.read_line()?;
            if line == expected {
                return Ok(());
            }
        }
    }

    fn read_line(&mut self) -> io::Result<String> {
        let mut line = String::new();
        if self.output.read_line(&mut line)? == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("{} closed its UCI output", self.name),
            ));
        }
        Ok(line.trim().to_owned())
    }
}

impl Drop for UciEngine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResultKind {
    Win(Color),
    Draw,
}

impl ResultKind {
    fn description(self, base_name: &str, opponent_name: &str, base_color: Color) -> String {
        match self {
            Self::Win(winner) if winner == base_color => {
                format!("{base_name} wins ({winner:?})")
            }
            Self::Win(winner) => format!("{opponent_name} wins ({winner:?})"),
            Self::Draw => "draw".to_owned(),
        }
    }
}

#[derive(Default)]
struct Score {
    wins: usize,
    draws: usize,
    losses: usize,
}

impl Score {
    fn record(&mut self, result: ResultKind, base_color: Color) {
        match result {
            ResultKind::Win(winner) if winner == base_color => self.wins += 1,
            ResultKind::Win(_) => self.losses += 1,
            ResultKind::Draw => self.draws += 1,
        }
    }

    fn percentage(&self, count: usize) -> f64 {
        count as f64 * 100.0 / GAMES as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_v1_results_from_its_perspective() {
        let mut score = Score::default();

        score.record(ResultKind::Win(Color::White), Color::White);
        score.record(ResultKind::Draw, Color::Black);
        score.record(ResultKind::Win(Color::White), Color::Black);
        score.record(ResultKind::Win(Color::Black), Color::White);

        assert_eq!(score.wins, 1);
        assert_eq!(score.draws, 1);
        assert_eq!(score.losses, 2);
    }

    #[test]
    fn resolves_version_names_under_versions_directory() {
        let versions_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("versions");

        assert_eq!(
            version_path(&versions_dir, BASE_VERSION).unwrap(),
            versions_dir.join(BASE_VERSION)
        );
        assert!(version_path(&versions_dir, "../Cargo.toml").is_err());
    }
}
