//! Before and after: still pictures for the window, and a page that plays both videos together in the browser.
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};

use crate::job::quiet;
use crate::store::Cut;

const WIDTH: u32 = 480;

pub enum Still {
    Loading,
    Ready(TextureHandle),
    Broken,
}

/// Stills are made by one thread, in the order in which they come into view.
pub struct Stills {
    known: HashMap<PathBuf, Still>,
    wanted: Sender<PathBuf>,
    made: Receiver<(PathBuf, Option<ColorImage>)>,
}

impl Stills {
    pub fn new(ctx: egui::Context) -> Self {
        let (wanted, jobs) = channel::<PathBuf>();
        let (send, made) = channel();
        std::thread::spawn(move || {
            for video in jobs {
                let picture = still(&video);
                if send.send((video, picture)).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
        });
        Self { known: HashMap::new(), wanted, made }
    }

    pub fn get(&mut self, ctx: &egui::Context, video: &Path) -> &Still {
        while let Ok((path, picture)) = self.made.try_recv() {
            let still = picture.map_or(Still::Broken, |p| Still::Ready(ctx.load_texture(path.to_string_lossy(), p, TextureOptions::LINEAR)));
            self.known.insert(path, still);
        }
        if !self.known.contains_key(video) {
            self.known.insert(video.to_owned(), Still::Loading);
            let _ = self.wanted.send(video.to_owned());
        }
        &self.known[video]
    }

    pub fn clear(&mut self) {
        self.known.retain(|_, s| matches!(s, Still::Loading));
    }
}

fn still(video: &Path) -> Option<ColorImage> {
    let out = quiet("ffmpeg").args(["-loglevel", "error", "-ss", "1", "-i"]).arg(video)
        .args(["-frames:v", "1", "-vf", &format!("scale={WIDTH}:-2"), "-f", "image2pipe", "-c:v", "png", "-"]).output().ok()?;
    let picture = image::load_from_memory(&out.stdout).ok()?.to_rgba8();
    Some(ColorImage::from_rgba_unmultiplied([picture.width() as usize, picture.height() as usize], &picture))
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Writes the page into the project folder and returns its path.
pub fn write_page(folder: &Path, cut: &Cut) -> io::Result<PathBuf> {
    let mut rows = String::new();
    for p in &cut.pairs {
        let name = escape(&p.name);
        let _ = write!(rows, "<section><h2>{}</h2><p>{}</p><div class=pair><figure><figcaption>Before</figcaption><video src=\"full/{name}.mp4\" controls loop preload=metadata></video></figure>\
<figure><figcaption>After</figcaption><video src=\"previews/{}/{name}.mp4\" controls loop muted preload=metadata></video></figure></div><button type=button>Play both</button></section>",
            escape(&p.kind), escape(&p.text), escape(&cut.name));
    }
    let page = format!("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content=\"width=device-width\"><title>Before and after: {0}</title><style>\
:root{{color-scheme:light dark;--a:#0b6b47;--t:#fff}}@media(prefers-color-scheme:dark){{:root{{--a:#6ee7a8;--t:#0c1411}}}}body{{font:16px/1.5 system-ui;max-width:1300px;margin:32px auto;padding:0 20px}}\
h2{{margin:40px 0 4px;text-transform:capitalize}}p{{margin:0 0 12px;opacity:.8}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}figure{{margin:0}}figcaption{{font-weight:600;margin-bottom:4px}}\
video{{width:100%;border-radius:10px}}button{{font:inherit;font-weight:600;margin-top:8px;padding:8px 18px;border:0;border-radius:8px;background:var(--a);color:var(--t);cursor:pointer}}\
button:focus-visible{{outline:3px solid currentColor;outline-offset:2px}}@media(max-width:700px){{.pair{{grid-template-columns:1fr}}}}</style>\
<h1>Before and after: {0}</h1><p>Left is the model you started from, right the smaller one. Same prompt and seed. The sound of the right video is off at first.</p>{rows}\
<script>for(const b of document.querySelectorAll('button'))b.onclick=()=>{{for(const v of b.parentElement.querySelectorAll('video')){{v.currentTime=0;v.play()}}}}</script></html>", escape(&cut.name));
    let path = folder.join(format!("compare_{}.html", cut.name));
    fs::write(&path, page)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Pair;

    #[test]
    fn prompts_cannot_break_the_page() {
        let dir = tempfile::tempdir().unwrap();
        let pair = Pair { name: "a".into(), kind: "cars".into(), text: "<script>alert(\"x\")</script>".into(), before: PathBuf::new(), after: PathBuf::new() };
        let cut = Cut { name: "quick25".into(), removed: 0.25, better_than_quick: None, columns: vec![], risks: vec![], pairs: vec![pair] };
        let page = fs::read_to_string(write_page(dir.path(), &cut).unwrap()).unwrap();
        assert!(page.contains("&lt;script&gt;alert") && !page.contains("<script>alert"));
        assert!(page.contains("previews/quick25/a.mp4"));
    }
}
