//! Runs the commands of the Python tool outside the window's thread, one after the other, and reports how far they are.
use std::collections::VecDeque;
use std::io::{BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const LOG_LINES: usize = 2000;

/// One command. `title` is what the user reads while it runs.
#[derive(Clone, Debug, Default)]
pub struct Step {
    pub title: String,
    pub program: PathBuf,
    pub args: Vec<String>,
}

impl Step {
    pub fn new(title: &str, program: impl Into<PathBuf>, args: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self { title: title.into(), program: program.into(), args: args.into_iter().map(Into::into).collect() }
    }
}

enum Event {
    Started(String),
    Line(String),
    Finished(Outcome),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Done,
    Stopped,
    Failed(String),
}

/// What the finished job was for, so that the app knows what to refresh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Install,
    Download,
    Shrink,
    Preview,
    Save,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
}

impl Progress {
    pub fn fraction(self) -> f32 {
        if self.total == 0 { 0.0 } else { (self.done as f32 / self.total as f32).clamp(0.0, 1.0) }
    }
}

/// Reads the progress from a line of the tool: `[3/63] animal_005`, `48/144 trials: ...`, `63 videos to make`.
pub fn parse_progress(line: &str) -> Option<Progress> {
    let pair = |text: &str| {
        let (a, b) = text.split_once('/')?;
        Some(Progress { done: a.trim().parse().ok()?, total: b.trim().parse().ok()? })
    };
    let line = line.trim();
    if let Some(rest) = line.strip_prefix('[') {
        return pair(rest.split_once(']')?.0);
    }
    if let Some((numbers, _)) = line.split_once(" trials:") {
        return pair(numbers);
    }
    let total = line.strip_suffix(" videos to make")?.parse().ok()?;
    Some(Progress { done: 0, total })
}

pub struct Job {
    pub kind: Kind,
    pub title: String,
    pub step: usize,
    pub steps: usize,
    pub progress: Option<Progress>,
    pub log: VecDeque<String>,
    pub outcome: Option<Outcome>,
    first: Option<(Instant, u64)>, // when this step reported progress for the first time, for the time left
    last: Option<Instant>,
    events: Receiver<Event>,
    child: Arc<Mutex<Option<Child>>>,
    stop: Arc<AtomicBool>,
}

impl Job {
    /// `wake` is called after every event, so that the window only draws when there is something new.
    pub fn start(kind: Kind, steps: Vec<Step>, wake: impl Fn() + Send + Sync + 'static) -> Self {
        let (send, events) = channel();
        let (child, stop) = (Arc::new(Mutex::new(None)), Arc::new(AtomicBool::new(false)));
        let (title, count) = (steps.first().map(|s| s.title.clone()).unwrap_or_default(), steps.len());
        let (child2, stop2, wake) = (child.clone(), stop.clone(), Arc::new(wake));
        std::thread::spawn(move || {
            let outcome = run_all(&steps, &send, &child2, &stop2, &wake);
            let _ = send.send(Event::Finished(outcome));
            wake();
        });
        Self { kind, title, step: 0, steps: count, progress: None, log: VecDeque::new(), outcome: None, first: None, last: None, events, child, stop }
    }

    pub fn running(&self) -> bool {
        self.outcome.is_none()
    }

    pub fn stopping(&self) -> bool {
        self.running() && self.stop.load(Ordering::SeqCst)
    }

    /// Takes in what happened since the last frame. True when the job has just ended.
    pub fn update(&mut self) -> bool {
        let mut ended = false;
        while let Ok(event) = self.events.try_recv() {
            match event {
                Event::Started(title) => {
                    self.step += 1;
                    self.title = title;
                    (self.progress, self.first, self.last) = (None, None, None);
                }
                Event::Line(line) => {
                    if let Some(p) = parse_progress(&line) {
                        let now = Instant::now();
                        self.first.get_or_insert((now, p.done));
                        self.last = Some(now);
                        self.progress = Some(p);
                    }
                    if self.log.len() == LOG_LINES {
                        self.log.pop_front();
                    }
                    self.log.push_back(line);
                }
                Event::Finished(outcome) => {
                    self.outcome = Some(outcome);
                    ended = true;
                }
            }
        }
        ended
    }

    /// Time left in this step, from the speed so far. Nothing until there is something to measure.
    pub fn time_left(&self) -> Option<Duration> {
        let (p, (start, from), last) = (self.progress?, self.first?, self.last?);
        let made = p.done.checked_sub(from).filter(|&n| n > 0)?;
        let each = last.duration_since(start).as_secs_f64() / made as f64;
        let left = each * p.total.saturating_sub(p.done) as f64 - last.elapsed().as_secs_f64();
        Some(Duration::from_secs_f64(left.max(0.0)))
    }

    /// Stops the command and everything it started.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(child) = self.child.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            kill_tree(child);
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        if self.running() {
            self.stop();
        }
    }
}

fn run_all(steps: &[Step], send: &Sender<Event>, slot: &Mutex<Option<Child>>, stop: &AtomicBool, wake: &Arc<impl Fn() + Send + Sync + 'static>) -> Outcome {
    for step in steps {
        if stop.load(Ordering::SeqCst) {
            return Outcome::Stopped;
        }
        let _ = send.send(Event::Started(step.title.clone()));
        wake();
        let mut child = match quiet(&step.program).args(&step.args).env("PYTHONUNBUFFERED", "1").env("PYTHONIOENCODING", "utf-8").env("PYTHONUTF8", "1")
            .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
        {
            Ok(child) => child,
            Err(e) => return Outcome::Failed(format!("Could not start {}: {e}", step.program.display())),
        };
        let pipes: [Option<Box<dyn Read + Send>>; 2] = [child.stdout.take().map(|p| Box::new(p) as _), child.stderr.take().map(|p| Box::new(p) as _)];
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);
        if stop.load(Ordering::SeqCst) {
            // Stop was pressed while the command was starting
            if let Some(child) = slot.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                kill_tree(child);
            }
        }
        let last = Arc::new(Mutex::new(String::new()));
        let readers: Vec<_> = pipes.into_iter().flatten().map(|pipe| {
            let (send, wake, last) = (send.clone(), wake.clone(), last.clone());
            std::thread::spawn(move || read_lines(pipe, |line| {
                last.lock().unwrap_or_else(|e| e.into_inner()).clone_from(&line);
                let _ = send.send(Event::Line(line));
                wake();
            }))
        }).collect();
        for reader in readers {
            let _ = reader.join();
        }
        let child = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        let status = child.map(|mut c| c.wait());
        if stop.load(Ordering::SeqCst) {
            return Outcome::Stopped;
        }
        match status {
            Some(Ok(s)) if s.success() => {}
            _ => {
                let text = last.lock().unwrap_or_else(|e| e.into_inner()).clone();
                return Outcome::Failed(if text.is_empty() { format!("\"{}\" ended with an error", step.title) } else { text });
            }
        }
    }
    Outcome::Done
}

/// Lines end with \n, or with \r in progress bars. Bytes that are not UTF-8 do not stop it.
fn read_lines(pipe: impl Read, mut each: impl FnMut(String)) {
    let mut line = Vec::new();
    let mut flush = |line: &mut Vec<u8>| {
        let text = String::from_utf8_lossy(line).trim_end().to_owned();
        line.clear();
        if !text.is_empty() {
            each(text);
        }
    };
    for byte in BufReader::new(pipe).bytes().map_while(Result::ok) {
        if byte == b'\n' || byte == b'\r' { flush(&mut line) } else { line.push(byte) }
    }
    flush(&mut line);
}

/// A command without a console window on Windows, in a process group of its own on Linux.
pub fn quiet(program: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut command = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    command
}

fn kill_tree(child: &mut Child) {
    #[cfg(unix)]
    // SAFETY: a plain system call. The group has the number of our own child, which we have not waited for yet.
    unsafe {
        libc::kill(-(child.id() as i32), libc::SIGTERM);
    }
    #[cfg(windows)]
    {
        let _ = quiet("taskkill").args(["/T", "/F", "/PID", &child.id().to_string()]).stdout(Stdio::null()).stderr(Stdio::null()).status();
        let _ = child.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_progress_of_the_tool() {
        let p = |done, total| Some(Progress { done, total });
        assert_eq!(parse_progress("[3/63] animal_005"), p(3, 63));
        assert_eq!(parse_progress("48/144 trials: plain cut 0.0736, best 0.0544 (trial 44)"), p(48, 144));
        assert_eq!(parse_progress("63 videos to make"), p(0, 63));
        for other in ["", "[notice] a new release of pip", "On 8 other prompts: plain cut 1.0", "lite25: 25.0% of the experts removed", "1/0"] {
            assert_eq!(parse_progress(other), None, "{other}");
        }
    }

    #[test]
    fn splits_lines_and_survives_bad_bytes() {
        let mut got = vec![];
        read_lines(&b"one\r\ntwo\rthr\xffee\n\nend"[..], |l| got.push(l));
        assert_eq!(got, ["one", "two", "thr\u{fffd}ee", "end"]);
    }

    #[cfg(unix)]
    fn wait(job: &mut Job) -> Outcome {
        let start = Instant::now();
        while job.running() {
            job.update();
            assert!(start.elapsed() < Duration::from_secs(20), "the job hangs");
            std::thread::sleep(Duration::from_millis(5));
        }
        job.outcome.clone().unwrap()
    }

    #[cfg(unix)]
    fn sh(title: &str, script: &str) -> Step {
        Step::new(title, "sh", ["-c", script])
    }

    #[cfg(unix)]
    #[test]
    fn runs_steps_in_order_and_stops_at_an_error() {
        let mut job = Job::start(Kind::Shrink, vec![sh("one", "echo '2 videos to make'; echo '[1/2] a'"), sh("two", "echo broken >&2; exit 3"), sh("never", "echo no")], || {});
        assert_eq!(wait(&mut job), Outcome::Failed("broken".into()));
        assert_eq!((job.step, job.title.as_str()), (2, "two"));
        assert!(!job.log.iter().any(|l| l == "no"));
    }

    #[cfg(unix)]
    #[test]
    fn stop_also_ends_what_the_command_started() {
        let mut job = Job::start(Kind::Shrink, vec![sh("long", "sleep 60 & echo $!; wait")], || {});
        while job.log.is_empty() {
            job.update();
            std::thread::sleep(Duration::from_millis(5));
        }
        let pid: i32 = job.log[0].parse().unwrap();
        job.stop();
        assert_eq!(wait(&mut job), Outcome::Stopped);
        std::thread::sleep(Duration::from_millis(100));
        let state = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
        assert!(state.is_empty() || state.contains(") Z "), "still there: {state}");
    }
}
